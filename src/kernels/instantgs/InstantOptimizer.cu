// InstantGS sparse Adam with Spirula's calibrated camera VJP and refinement state.
#include "engine/InstantGsOptim.h"
#include "core/AabbQuant.cuh"
#include "core/SplatVisitState.h"
#include "kernels/optim/ScreenSizeHinge.cuh"
#include "primitives/Primitive3DGS.cuh"
#include "kernels/instantgs/ScreenGradients.h"

namespace SlangProjectiveDepth {
#include "generated/set_namespace.cuh"
#include "generated/projective_depth.cuh"
}
namespace SlangPerSplatLosses {
#include "generated/set_namespace.cuh"
#include "generated/per_splat_losses.cuh"
}

#include "rasterizer/rasterizer.h"
#include "kernels/instantgs/InstantAdam.cuh"

namespace spirula::instantgs_optim {
namespace {

struct Settings {
    float means, rotation, scale, opacity, dc, sh;
    float ratio, ratio_reg, opacity_reg, scale_reg, erank, erank3, quat_reg;
    float dc_reg, sh_reg, screen_limit, screen_penalty;
    bool scale_agnostic;
};

__device__ __forceinline__ bool hasGradient(const Mean2DConicColorGrad& g, float opacity) {
    const auto* a = reinterpret_cast<const uint4*>(&g);
    const uint4 x = a[0], y = a[1];
    return ((x.x|x.y|x.z|x.w|y.x|y.y|y.z|y.w|__float_as_uint(opacity)) & 0x7fffffffu) != 0;
}

__device__ __forceinline__ float3 xyz(float4 v) {
    return make_float3(v.x,v.y,v.z);
}

__device__ __forceinline__ float dcReg(float x, const Settings& c) {
    constexpr float range = 0.5f / 0.28209479177387814f;
    return c.dc_reg * fmaxf(x-range, 0.f) + (c.dc_reg + c.sh_reg) * fminf(x+range, 0.f);
}

template<int B, int Degree, CameraDistortionType D = CameraDistortionType::OpenCV>
__global__ void __launch_bounds__(128) instantProjectionAdam(
    const __grid_constant__ Input in, const __grid_constant__ Gradients grads,
    const __grid_constant__ Settings c, IgAdamWarp* states, CameraDistortionCoeffsBuffer coeff
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < in.n;
    const int step = live ? in.steps[i] : 1;
    if (live && step == 1 && in.step > 1) {
        igAdamClearLane(states, i);
        if (in.g2.opacities) in.g2.opacities[i] = 0.f;
    }

    unsigned views = 0;
    #pragma unroll
    for (int v = 0; v < B; ++v) {
        const int j = v * in.n + i;
        if (live && !aabb16_is_empty(in.aabb[j]) && hasGradient(grads.packed[j], grads.opacity[j]))
            views |= 1u << v;
    }
    const bool update = views != 0;
    if (live && !update) {
        if (in.visit) in.visit[i] = visit_step(in.visit[i], false);
        if (in.densify_score) in.densify_score[i] = 0.f;
    }
    if (!__any_sync(kFullMask, update)) return;
    __syncwarp();
    // Prefetch the block's parameter-independent shared exponents.
    if ((i & 31) == 0) {
        const auto* warp = states + (i >> 5);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(warp->sh_exponents));
    }

    using Prim = Vanilla3DGS<Degree>;
    typename Prim::World world = Prim::World::zero(), g = Prim::World::zero();
    float sh[45] = {};
    g.features_sh = sh;
    const auto w = in.world;
    const auto depth = in.depth;
    float depth_grad = 0.f;
    bool depth_active = false;
    if (update) {
        world.mean = w.means[i];
        world.quat = w.quats[i];
        world.scale = w.scales[i];
        world.opacity = w.opacities[i];
        world.features_dc = w.dc[i];
        world.features_sh = reinterpret_cast<float*>(w.sh + 15LL*i);
        #pragma unroll
        for (int v = 0; v < B; ++v) {
            if (!(views & (1u<<v))) continue;
            const int j = v * in.n + i;
            const auto d = grads.packed[j];
            typename Prim::Screen s;
            s.xy = make_float2(d.dL_dmean2D.x * (2.f/in.width), d.dL_dmean2D.y * (2.f/in.height));
            s.conic = make_float3(d.dL_dconic2D.x, 2.f*d.dL_dconic2D.y, d.dL_dconic2D.z);
            s.depth = 0.f;
            s.opac = grads.opacity[j];
            s.rgb = d.dL_dcolors;
            const auto r0 = in.viewmats[4*v], r1 = in.viewmats[4*v+1], r2 = in.viewmats[4*v+2];
            float3x3 R = {r0.x,r0.y,r0.z, r1.x,r1.y,r1.z, r2.x,r2.y,r2.z};
            const float4 k = in.intrins[v];
            ProjCameraT<D> cam = {R, {r0.w,r1.w,r2.w}, k.x,k.y,k.z,k.w,
                                  (uint32_t)in.width,(uint32_t)in.height,coeff.template load<D>(v)};
            float3x3 dR = {};
            float3 dt = {};
            world.template project_vjp<CameraModelType::PINHOLE,D,false,32>(cam,s,g,dR,dt);
        }
        if (in.visit) in.visit[i] = visit_step(in.visit[i], g.opacity != 0.f);
        depth_active = depth.states && in.radii && in.radii[i] > 0 &&
            (dot(g.mean,g.mean) + dot(g.scale,g.scale) > 0.f) && depth.states[i].x > 0.f;
        if (depth_active) {
            const auto a = xyz(depth.centers[int(depth.states[i].x)-1]);
            const auto eye = xyz(depth.centers[depth.camera_indices[0]]);
            depth_grad = SlangProjectiveDepth::projective_depth_gradient(a,eye,world.mean,
                g.mean,g.scale,depth.single_photometric);
        }

        FixedArray<float,5> weights = {1.f,1.f,1.f,1.f,1.f};
        float3 ds = {};
        float4 dq = {};
        float da = 0.f;
        SlangPerSplatLosses::per_splat_losses_bwd(world.scale,world.opacity,world.quat,weights,
            &ds,&da,&dq,c.opacity_reg,c.scale_reg,c.ratio,c.ratio_reg,c.erank,c.erank3,c.quat_reg,false);
        g.scale += ds;
        g.quat += dq;
        g.opacity += da;
        g.features_dc += make_float3(dcReg(world.features_dc.x,c), dcReg(world.features_dc.y,c),
                                     dcReg(world.features_dc.z,c));
        if (in.densify_score)
            in.densify_score[i] = expf(fmaxf(world.scale.x, fmaxf(world.scale.y, world.scale.z))) *
                                  sqrtf(dot(g.mean, g.mean));
    }

    constexpr float beta1=0.6f, beta2=0.9985f, eps=1.e-8f;
    float inv1 = 1.f / (1.f - powf(beta1, (float)step));
    float inv2 = rsqrtf(1.f - powf(beta2, (float)step));
    const IgAdamStep a{beta1,beta2,eps,inv2,(unsigned)in.step,
        inv1*c.means, inv1*c.rotation, inv1*c.scale, inv1*c.opacity, inv1*c.dc, inv1*c.sh};
    if (update && in.radii && in.radii[i] > c.screen_limit && c.screen_penalty > 0.f)
        g.scale += screen_size_hinge_grad(in.radii[i], c.screen_limit, c.screen_penalty, world.scale,
                                          igScaleRoot(states, i) * inv2 + eps);
    // Spirula optionally preconditions the two position moments separately.
    // Do this after calculating the depth and refinement scores in world units.
    float3 variance_grad = g.mean;
    if (update && c.scale_agnostic) {
        const float3 s = world.scale;
        g.mean = SlangProjectionUtils::apply_covar_to_vec(world.quat,
            {expf(.5f*s.x), expf(.5f*s.y), expf(.5f*s.z)}, g.mean) *
            sqrtf(2.f * __logf(fmaxf(255.f * sigmoid(world.opacity), 1.00001f)));
        variance_grad = variance_grad * (in.radii[i] * 0.6f);
    }
    igAdamGeometry(states,a,i,in.n,update,reinterpret_cast<float*>(w.means),
        reinterpret_cast<float*>(w.quats),reinterpret_cast<float*>(w.scales),w.opacities,
        &g.mean.x,&g.quat.x,&g.scale.x,g.opacity,&variance_grad.x);
    if (live && in.g2.opacities) in.g2.opacities[i] = igOpacityMoment2(states,i);
    if (update) {
        if (depth_active) {
            float4 status = depth.states[i];
            auto anchor = xyz(depth.centers[int(status.x)-1]);
            auto eye = xyz(depth.centers[depth.camera_indices[0]]);
            float3 m = w.means[i], scale = w.scales[i];
            SlangProjectiveDepth::projective_depth_update(anchor,eye,depth.lr,depth.angular_lr,
                depth.single_photometric,depth.angular_relative,depth_grad,depth.information[i],
                &status,&m,&scale,depth.angular_bound ? depth.angular_bound[i] : -1.f);
            w.means[i] = m;
            w.scales[i] = scale;
            depth.states[i] = status;
        }
    }
    igAdamRGB(states,a,i,in.n,update,0,reinterpret_cast<float*>(w.dc),&g.features_dc.x);
    #pragma unroll
    for (int k=0; k<Degree*(Degree+2); ++k) {
        if (update) {
            const float3 x = w.sh[15LL*i+k];
            sh[3*k]   += c.sh_reg*x.x;
            sh[3*k+1] += c.sh_reg*x.y;
            sh[3*k+2] += c.sh_reg*x.z;
        }
        igAdamRGB(states,a,i,in.n,update,k+1,reinterpret_cast<float*>(w.sh),sh+3*k);
    }
}
}  // namespace

void update(const Input& in,const OptimConfig& cfg) {
    const auto grads = pending;
    pending = {};
    if (in.views != grads.views || in.n != grads.n || in.screen != grads.screen ||
        !grads.packed || !grads.opacity || !in.steps || in.n < 1 || in.capacity < in.n)
        throw std::logic_error("InstantGS Adam requires gradients from the current raster step");
    if (in.model != CameraModelType::PINHOLE || in.sh_degree < 0 || in.num_sh != 15 ||
        in.views < 1 || in.views > 2 || in.distortion == CameraDistortionType::ThinPrism)
        throw std::invalid_argument("InstantGS Adam requires PINHOLE or OPENCV, one/two views and SH3 storage");
    static_assert(sizeof(IgAdamWarp) == kMomentBlockBytes);
    const size_t bytes = moment_bytes(in.capacity);
    auto* states = static_cast<IgAdamWarp*>(moments(in.capacity));
    if (in.step == 1) requireCuda(cudaMemsetAsync(states,0,bytes), "reset InstantGS moments");
    if (cfg.use_scale_agnostic_mean && !in.radii)
        throw std::invalid_argument("Scale-agnostic Adam needs projected radii");
    const float r = 1.f/in.n;
    const Settings c{cfg.lr_means,cfg.lr_quats,cfg.lr_scales,cfg.lr_opacities,
        cfg.lr_features_dc,cfg.lr_features_sh,cfg.max_gauss_ratio,cfg.scale_regularization_weight*r,
        cfg.mcmc_opacity_reg_weight*r,cfg.mcmc_scale_reg_weight*r,cfg.erank_reg_weight*r,
        cfg.erank_reg_weight_s3*r,cfg.quat_norm_reg_weight*r,cfg.dc_reg_weight*(2.f/3.f),
        cfg.sh_reg_weight*(2.f/3.f)*r,cfg.max_screen_size,cfg.max_screen_size_penalty,
        cfg.use_scale_agnostic_mean};
    // A zero coefficient row implements the undistorted pinhole model.
    auto args = in;
    args.sh_degree = std::min(in.sh_degree, 3);
    if (in.distortion == CameraDistortionType::None) args.dist_coeffs = nullptr;
    const int blocks = 1+(in.n-1)/128;
    auto launch = [&](auto degree) {
        constexpr int d = decltype(degree)::value;
        if (in.views == 2)
            instantProjectionAdam<2,d><<<blocks,128>>>(args,grads,c,states,args.dist_coeffs);
        else
            instantProjectionAdam<1,d><<<blocks,128>>>(args,grads,c,states,args.dist_coeffs);
    };
    switch (args.sh_degree) {
        case 0: launch(std::integral_constant<int,0>{}); break;
        case 1: launch(std::integral_constant<int,1>{}); break;
        case 2: launch(std::integral_constant<int,2>{}); break;
        default: launch(std::integral_constant<int,3>{}); break;
    }
    requireCuda(cudaGetLastError(), "InstantGS projection backward and sparse Adam");
    if (env_on("INSTANTGS_TRACE") && (in.step == 1 || in.step % 1000 == 0))
        fprintf(stderr,"[instantgs] sparse Adam step=%d B=%d P=%d SH=%d dist=%d moments=%zu direct=1\n",
            in.step,in.views,in.n,args.sh_degree,(int)in.distortion,bytes);
}
}  // namespace spirula::instantgs_optim
