// Bridge the native image cache, calibrated views and splat storage to InstantGS.
#include "engine/EnginePaper.h"
#include "core/Camera.h"
#include "core/Env.h"
#include "core/HardwareThreads.h"
#include "data/DataManager.h"
#include "engine/Engine.h"
#include "engine/EngineCommon.h"
#include "engine/EngineState.h"
#include "engine/PanoramaFaces.h"
#include "kernels/instantgs/paper/PaperApi.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void requireCuda(cudaError_t status,const char* operation) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(operation)+" "+cudaGetErrorString(status));
}
float camera_extent(const std::vector<spirula::paper::Camera>& cams,std::array<float,3>& center) {
    std::array<double,3> avg{};
    std::vector<std::array<double,3>> centers(cams.size());
    for (size_t i=0;i<cams.size();++i) {
        const auto& r=cams[i].w2c;
        for(int c=0;c<3;++c) {
            centers[i][c]=-(double(r[c])*r[3]+double(r[c+4])*r[7]+double(r[c+8])*r[11]);
            avg[c]+=centers[i][c]/cams.size();
        }
    }
    std::copy_n(avg.data(),3,center.data());
    double farthest=0;
    for(auto p:centers) {
        double sq=0;
        for(int c=0;c<3;++c) sq+=(p[c]-avg[c])*(p[c]-avg[c]);
        farthest=std::max(farthest,sq);
    }
    return farthest>0 ? float(1.1*std::sqrt(farthest)) : 1.f;
}

float scene_reach(const spirula::paper::Input& in) {
    std::vector<float> xyz(size_t(in.n)*3),distance(in.n);
    requireCuda(cudaMemcpy(xyz.data(),in.xyz,xyz.size()*sizeof(float),cudaMemcpyDeviceToHost),
                "InstantGS initial points");
    for (int i=0;i<in.n;++i)
        distance[i]=std::hypot(xyz[i*3]-in.center[0],xyz[i*3+1]-in.center[1],xyz[i*3+2]-in.center[2]);
    const auto middle=distance.begin()+in.n/2;
    std::nth_element(distance.begin(),middle,distance.end());
    return std::max(in.extent,*middle);
}
}

PaperTimings engine_train_paper(const std::vector<int32_t>& indices,int image_count,
    int steps,int seed,float compact,float ssim,bool ppisp,bool grid,float grid_lr,float grid_tv) {
    auto& s=engine();
    if (!s.dm || indices.empty() || !s.world.initialized || s.num_sh!=15 || s.sb_lobes ||
        s.world.sh_value_bits!=32 || s.max_num_splats>INT32_MAX || s.dm->has_depths() ||
        s.dm->has_normals())
        throw std::invalid_argument("InstantGS needs RGB views and FP32 SH3 input");
    if (ppisp && (!s.ppisp.enabled || s.ppisp.num_params!=9 || !s.ppisp.use_adagrad ||
        s.ppisp.params.size<0>()!=image_count || s.ppisp.param_type!="no_crf_no_vig"))
        throw std::invalid_argument("InstantGS requires per-image no_crf_no_vig PPISP with AdaGrad");
    spirula::paper::Input in{};
    auto& cw=s.calib_warp;
    if (cw.enabled) {
        if (cw.D!=2 || cw.params.size<0>()!=image_count)
            throw std::invalid_argument("InstantGS needs a two-component warp per training view");
        in.warp_params=cw.params.data_ptr();
        in.warp_n=cw.grid_n; in.warp_start=cw.start_step;
        in.warp_step=cw.step; in.warp_smooth=cw.smooth;
    }
    if (grid) {
        auto& bg=s.bilagrid_rgb;
        if (!bg.enabled || bg.type!="ppisp" || bg.quantize_value() || !bg.use_adagrad ||
            bg.grids.size<0>()!=image_count || bg.grids.size<1>()!=8 || bg.grids.size<2>()!=16 ||
            bg.grids.size<3>()!=16 || bg.grids.size<4>()!=9)
            throw std::invalid_argument("InstantGS requires a 16x16x8 PPISP RGB bilateral grid");
        in.grid_params=bg.grids.data_ptr();
        in.grid_lr=grid_lr; in.grid_tv=grid_tv;
    }
    std::map<std::array<float,13>,int> intrinsics;
    int fisheye_views=0,panoramas=0;
    size_t largest_panorama=0;
    std::vector<size_t> panorama_pixels(indices.size());
    std::vector<PanoramaFace> faces;    // per camera, unused by a photo
    std::vector<int32_t> photo;         // per camera, its image
    DecodedBatch b;
    in.cameras.reserve(indices.size());
    for(size_t row=0;row<indices.size();++row) {
        s.dm->fetch_camera(indices[row],b);
        const size_t bytes=size_t(b.input_width)*b.input_height*3;
        const bool fisheye=b.model==CameraModelType::FISHEYE;
        const bool panorama=b.K>1 && b.input_model==CameraModelType::EQUIRECTANGULAR;
        if((b.K!=1 && !panorama) || b.num!=b.K || (!fisheye && b.model!=CameraModelType::PINHOLE) ||
           b.rgb_dtype!=PixelDType::UINT8 || b.rgb_buffer.size()!=bytes || !b.input_source_models.empty() ||
           b.resolution_divisor!=1 || b.post_offsets.empty() || b.viewmats.size()!=size_t(16*b.K) ||
           b.intrins.size()!=size_t(4*b.K) || (panorama && b.face_axes.size()!=size_t(9*b.K)) ||
           b.post_offsets[0]<0 || b.post_offsets[0]+b.K>image_count)
            throw std::invalid_argument("Expected 8-bit RGB pinhole, radial fisheye or panorama views");
        if (panorama) {
            ++panoramas;
            largest_panorama=std::max(largest_panorama,bytes);
            panorama_pixels[row]=bytes/3;
            auto passes=b.face_passes;
            if (passes.empty()) passes.push_back({0,b.K,b.width,b.height});
            for (const auto& pass:passes) for (int k=pass.k0;k<pass.k1;++k) {
                PanoramaFace face{int(row),b.input_width,b.input_height,pass.width,pass.height};
                std::copy_n(&b.intrins[4*k],4,face.intrins.data());
                std::copy_n(&b.face_axes[9*k],9,face.axes.data());
                spirula::paper::Camera cam{};
                cam.width=face.width; cam.height=face.height;
                cam.fx=face.intrins[0]; cam.fy=face.intrins[1]; cam.cx=face.intrins[2]; cam.cy=face.intrins[3];
                std::copy_n(&b.viewmats[16*k],16,cam.w2c.data());
                const std::array<float,13> key{cam.fx,cam.fy,cam.cx,cam.cy};
                cam.camera_id=intrinsics.try_emplace(key,int(intrinsics.size())).first->second;
                cam.image_id=b.post_offsets[0]+k;
                cam.source=int(row);
                in.cameras.push_back(cam);
                faces.push_back(face);
                photo.push_back(-1);
            }
            continue;
        }
        spirula::paper::Camera cam{};
        cam.width=b.width; cam.height=b.height;
        cam.fx=b.intrins[0]; cam.fy=b.intrins[1]; cam.cx=b.intrins[2]; cam.cy=b.intrins[3];
        cam.fisheye=fisheye;
        fisheye_views+=int(fisheye);
        if (b.distortion!=CameraDistortionType::None && b.dist_coeffs.size()>=8) {
            const float* d=b.dist_coeffs.data();
            // A fisheye keeps k1 to k4 apart from its tangential and prism terms.
            const bool prism=b.distortion==CameraDistortionType::ThinPrism;
            if (!fisheye) std::copy_n(d,4,cam.distortion.data());
            else {
                std::copy_n(d,prism ? 4 : 2,cam.distortion.data());
                std::copy_n(d+(prism ? 4 : 2),prism ? 4 : 2,cam.prism.data());
            }
        }
        std::copy_n(b.viewmats.data(),16,cam.w2c.data());
        std::array<float,13> key{cam.fx,cam.fy,cam.cx,cam.cy};
        key[8]=float(fisheye);
        std::copy_n(cam.distortion.data(),4,key.data()+4);
        std::copy_n(cam.prism.data(),4,key.data()+9);
        cam.camera_id=intrinsics.try_emplace(key,int(intrinsics.size())).first->second;
        cam.image_id=b.post_offsets[0];
        cam.source=int(row);
        in.cameras.push_back(cam);
        faces.emplace_back();
        photo.push_back(indices[row]);
    }
    s.dm->stop_prefetch();
    in.read_threads=int(std::clamp(spirula::hardware_threads(),1u,16u));
    // Decoded panoramas held for their other faces, about 3 GB. Each reader may
    // already be on the next window's.
    const size_t held=panoramas ? std::clamp<size_t>((size_t(3)<<30)/largest_panorama,8,80) : 0;
    in.masked=s.dm->has_masks();
    const auto read_photo=[&](int32_t image,size_t pixels,uint8_t* out) {
        s.dm->read_rgb(image,out);
        if (in.masked) s.dm->read_mask(image,out+3*pixels);
    };
    PanoramaFaces panorama_faces([&](int row,uint8_t* out) {
        read_photo(indices[row],panorama_pixels[row],out);
    },held+in.read_threads,in.masked);
    in.source_window=int(held);
    in.wide=2*size_t(fisheye_views)>=indices.size();
    in.read_image=[&](size_t i,uint8_t* out) {
        if (photo[i]<0) panorama_faces.read(faces[i],out);
        else read_photo(photo[i],size_t(in.cameras[i].width)*in.cameras[i].height,out);
    };
    const char* stream=spirula::env("INSTANTGS_STREAM");
    in.stream_images=stream && *stream ? std::atoi(stream) : -1;
    PaperTimings timing;
    int result=0;
    // Keep the upstream endpoints for the two paper presets. Long runs count actual updates.
    in.steps=steps+(steps>1600); in.quality=(steps!=1000); in.seed=seed;
    in.capacity=int(s.max_num_splats); in.n=int(s.cur_num_splats); in.degree=3;
    in.extent=camera_extent(in.cameras,in.center); in.compact=compact; in.ssim=ssim;
    in.out_count=&result; in.train_seconds=&timing.seconds; in.peak_mib=&timing.sampled_mib;
    in.xyz=(float*)s.world.means.data_ptr(); in.dc=(float*)s.world.features_dc.data_ptr();
    in.sh=(float*)s.world.features_sh.data_ptr(); in.rotation=(float*)s.world.quats.data_ptr();
    in.scale=(float*)s.world.scales.data_ptr(); in.opacity=s.world.opacities.data_ptr();
    in.camera_count=int(intrinsics.size()); in.image_count=image_count;
    in.use_ppisp=ppisp;
    in.ppisp=ppisp ? s.ppisp.params.data_ptr() : nullptr;
    in.reach=scene_reach(in);
    std::fprintf(stderr,"[instantgs-paper] views=%zu intrinsics=%d extent=%.7f reach=%.7f PPISP=%d "
                 "compact=%.2f seed=%d\n",in.cameras.size(),in.camera_count,in.extent,in.reach,int(ppisp),compact,seed);
    if (fisheye_views) std::fprintf(stderr,"[instantgs-paper] accelerated fisheye=%d/%zu\n",fisheye_views,indices.size());
    if (panoramas) std::fprintf(stderr,"[instantgs-paper] accelerated panoramas=%d/%zu\n",panoramas,indices.size());
    if (in.masked) std::fprintf(stderr,"[instantgs-paper] masks: ignored pixels are not learned\n");
    spirula::paper::train(in);
    auto check_table=[&](const char* label, const float* table, int stride) {
        if (!table) return;
        std::vector<float> params(size_t(image_count)*stride);
        requireCuda(cudaMemcpy(params.data(),table,params.size()*sizeof(float),cudaMemcpyDeviceToHost),
                    "InstantGS appearance validation");
        double norm=0;
        int trained=0;
        for (const auto& c:in.cameras) {
            double sq=0;
            for (int j=0;j<stride;++j) {
                double a=params[size_t(stride)*c.image_id+j];
                sq+=a*a;
            }
            norm+=sq;
            trained+=sq>0;
        }
        if(!std::isfinite(norm)) throw std::runtime_error(std::string(label)+" parameter overflow");
        std::fprintf(stderr,"[instantgs-paper] %s updated=%d/%zu norm=%.7g\n",
                     label,trained,in.cameras.size(),std::sqrt(norm));
    };
    check_table("PPISP",in.ppisp,9);
    check_table("CalibWarp",in.warp_params,2*in.warp_n*in.warp_n);
    check_table("Bilagrid",in.grid_params,16*16*8*9);
    s.cur_num_splats=result;
    s.sh_degree=3;
    // InstantGS blurs by 0.1 px^2 and scales opacity to match: Spirula's "mip",
    // not its "3dgs" (0.3 px^2, no scaling). The label drives every later render.
    s.primitive="mip";
    s.world.features_sh_seeded=true;
    ++s.stochastic.revision;
    DevicePool::global().set_splat_counts(s.cur_num_splats,s.max_num_splats);
    return timing;
}
