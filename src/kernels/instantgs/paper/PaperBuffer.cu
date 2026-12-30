#include "PaperBuffer.h"
namespace igbuf {
template<class T> __global__ void indices(T* p,int64_t n) {
    const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i<n) p[i]=T(i);
}
void arange_out(const Tensor& t,int64_t n) {
    if(!n) return;
    IG_ENSURE(n<=t.numel(),"Index buffer too small");
    if(t.scalar_type()==kInt) indices<<<(n+255)/256,256>>>(t.data_ptr<int>(),n);
    else if(t.scalar_type()==kLong) indices<<<(n+255)/256,256>>>(t.data_ptr<int64_t>(),n);
    else throw std::invalid_argument("Unsupported index type");
    IG_CUDA(cudaGetLastError());
}
} // namespace igbuf
