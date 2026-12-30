#pragma once

// Equidistant lens with four radial terms in angle space. See
// projection_utils.slang, fisheye_proj and DistThinPrism (radial part).
struct FishRadial {
    float k, b, d; // q=(x,y)*k, grad(k)=(x*b,y*b,d)
    float c, e, f; // c=b_r/r, e=b_z, f=d_z
};

__device__ __forceinline__ bool fishVisible(float3 p)
{
    const float r2=p.x*p.x+p.y*p.y;
    return r2+p.z*p.z>1e-12f && (p.z>0.f || r2>1e-12f*p.z*p.z);
}

__device__ __forceinline__ float fishSortDepth(float3 p)
{
    // The compiled order (generated/primitive_3dgs.cuh), not get_sorting_depth in
    // projection_utils.slang: any other order trains veils only the final render shows.
    const float r2=p.x*p.x+p.y*p.y, z2=p.z*p.z;
    return sqrtf(sqrtf(z2*z2+0.001953125f*r2*r2));
}

__device__ __forceinline__ FishRadial fishRadial(float3 p, float k1, float k2, float k3, float k4,
                                                   bool* valid=nullptr)
{
    const float x=p.x, y=p.y, z=p.z, r2=x*x+y*y;
    const float r=sqrtf(r2), t=atan2f(r,z), u=t*t;
    const float scale=1.f+u*(k1+u*(k2+u*(k3+u*k4)));
    const float slope=1.f+u*(3*k1+u*(5*k2+u*(7*k3+u*9*k4)));
    if (valid) {
        const float t2=u/fmaxf(r2,1e-30f);
        const float b=t2*(2*k1+u*(4*k2+u*(6*k3+u*8*k4)));
        const float m=fminf(scale*slope,fminf(scale+b*x*x,scale+b*y*y));
        *valid=scale>=0.f && m>.25f && m<4.f;
    }
    if (z>0.f && r2<.0025f*z*z) {
        // Series for theta_d/r eliminates cancellation in both derivatives
        // at the optical axis. v=(r/z)^2.
        const float iz=1.f/z, iz2=iz*iz, v=r2*iz2;
        const float a=k1-1.f/3.f, h=k2-k1+.2f, j=k3-5.f/3.f*k2+14.f/15.f*k1-1.f/7.f;
        return {iz*(1.f+v*(a+v*(h+v*j))), 2*iz*iz2*(a+v*(2*h+3*v*j)),
                -iz2*(1.f+v*(3*a+v*(5*h+7*v*j))), 4*iz2*iz2*iz*(2*h+6*v*j),
                -2*iz2*iz2*(3*a+v*(10*h+21*v*j)), iz2*iz*(2.f+v*(12*a+v*(30*h+56*v*j)))};
    }
    const float curve=t*(6*k1+u*(20*k2+u*(42*k3+u*72*k4)));
    const float ir=1.f/r, ir2=ir*ir, inv=1.f/(r2+z*z), inv2=inv*inv;
    const float k=t*scale*ir, b=(slope*z*inv-k)*ir2;
    return {k,b,-slope*inv,((curve*z*ir-2*slope)*z*inv2-3*b)*ir2,
            (2*slope-curve*z*ir)*inv2,(curve*r+2*slope*z)*inv2};
}

__device__ __forceinline__ FishRadial fishRadial(float3 p, const ViewIntrinsics& l, bool* valid=nullptr)
{
    // The two slots storing p1,p2 for OPENCV store k3,k4 for OPENCV_FISHEYE.
    return fishRadial(p,l.k1,l.k2,l.p1,l.p2,valid);
}

// The tangential and thin prism terms, a quadratic form in the undistorted
// angle coordinates (u,v). See DistThinPrism.
struct FishPrism {
    FishRadial lens;            // of the undistorted fisheye
    float u, v;
    float xu, xv, yv, xx, yu, yy; // half its second derivatives

    __device__ __forceinline__ FishPrism(float3 p, const ViewIntrinsics& l)
        : lens(fishRadial(p,0.f,0.f,0.f,0.f)), u(p.x*lens.k), v(p.y*lens.k),
          xu(3*l.prism[1]+l.prism[2]), xv(l.prism[0]), yv(3*l.prism[0]+l.prism[3]),
          xx(l.prism[1]+l.prism[2]), yu(l.prism[0]+l.prism[3]), yy(l.prism[1]) {}

    __device__ __forceinline__ float2 shift() const
    {
        return {xu*u*u+2*xv*u*v+xx*v*v, yu*u*u+2*yy*u*v+yv*v*v};
    }
    // d shift / d (u,v), row major.
    __device__ __forceinline__ float4 slope() const
    {
        return {2*(xu*u+xv*v), 2*(xv*u+xx*v), 2*(yu*u+yy*v), 2*(yy*u+yv*v)};
    }
};

__device__ __forceinline__ ProjectionJacobian fishJacobian(float3 p, const FishRadial& a)
{
    const float x=p.x, y=p.y, xy=a.b*x*y;
    return {a.k+a.b*x*x,xy,a.d*x,xy,a.k+a.b*y*y,a.d*y};
}

__device__ __forceinline__ ProjectionJacobian fishJacobian(float3 p, const ViewIntrinsics& l)
{
    auto j=fishJacobian(p,fishRadial(p,l));
    if (l.has_prism) {
        const FishPrism prism(p,l);
        const auto e=fishJacobian(p,prism.lens);
        const float4 s=prism.slope();
        j.xx+=s.x*e.xx+s.y*e.yx; j.xy+=s.x*e.xy+s.y*e.yy; j.xz+=s.x*e.xz+s.y*e.yz;
        j.yx+=s.z*e.xx+s.w*e.yx; j.yy+=s.z*e.xy+s.w*e.yy; j.yz+=s.z*e.xz+s.w*e.yz;
    }
    const float fx=l.focal_x, fy=l.focal_y;
    return {fx*j.xx,fx*j.xy,fx*j.xz,fy*j.yx,fy*j.yy,fy*j.yz};
}

// Adjoint of the mean and the full 2x3 projection Jacobian. All upstream
// values are already scaled by the two per-view focal lengths.
__device__ __forceinline__ float3 fishBackward(float3 p, const FishRadial& a, float gx, float gy,
                                               float3 u, float3 v)
{
    const float x=p.x, y=p.y;
    const float tx=x*u.x+y*v.x, ty=x*u.y+y*v.y, tz=x*u.z+y*v.z;
    const float dotxy=x*tx+y*ty, g=x*gx+y*gy+u.x+v.y;
    const float s=a.b*g+a.c*dotxy+a.e*tz;
    return {a.k*gx+x*s+a.b*(tx+x*u.x+y*u.y)+a.d*u.z,
            a.k*gy+y*s+a.b*(ty+x*v.x+y*v.y)+a.d*v.z,
            a.d*g+a.e*dotxy+a.f*tz};
}

__device__ __forceinline__ float3 fishBackward(float3 p, const ViewIntrinsics& l, float gx, float gy,
                                               float3 u, float3 v)
{
    float3 d=fishBackward(p,fishRadial(p,l),gx,gy,u,v);
    if (l.has_prism) {
        // Through (u,v): the shift itself, and its slope inside the Jacobian.
        const FishPrism c(p,l);
        const auto e=fishJacobian(p,c.lens);
        const float4 s=c.slope();
        const float uu=u.x*e.xx+u.y*e.xy+u.z*e.xz, uv=u.x*e.yx+u.y*e.yy+u.z*e.yz;
        const float vu=v.x*e.xx+v.y*e.xy+v.z*e.xz, vv=v.x*e.yx+v.y*e.yy+v.z*e.yz;
        const float hx=s.x*gx+s.z*gy+2*(c.xu*uu+c.xv*uv+c.yu*vu+c.yy*vv);
        const float hy=s.y*gx+s.w*gy+2*(c.xv*uu+c.xx*uv+c.yy*vu+c.yv*vv);
        const float3 a={s.x*u.x+s.z*v.x,s.x*u.y+s.z*v.y,s.x*u.z+s.z*v.z};
        const float3 b={s.y*u.x+s.w*v.x,s.y*u.y+s.w*v.y,s.y*u.z+s.w*v.z};
        const float3 t=fishBackward(p,c.lens,hx,hy,a,b);
        d={d.x+t.x,d.y+t.y,d.z+t.z};
    }
    return d;
}
