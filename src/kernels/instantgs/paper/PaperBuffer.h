// Contiguous CUDA storage for the training graph. Copies share a live view,
// whereas narrow and detach share the data with independent shape metadata.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace igbuf {
template<class... Args> [[noreturn]] inline void fail(Args&&... args) {
    std::ostringstream msg;
    (msg << ... << args);
    throw std::runtime_error(msg.str());
}
#define IG_ENSURE(ok, ...) do { if (!(ok)) igbuf::fail(__VA_ARGS__); } while (0)
#define IG_CUDA(expr) do { auto ig_status = (expr); if (ig_status != cudaSuccess) \
    igbuf::fail(#expr, " ", cudaGetErrorString(ig_status)); } while (0)

using Half = __half;
enum ScalarType { kByte, kChar, kShort, kInt, kLong, kBool, kHalf, kFloat, kDouble };
enum Location { kCUDA };
inline size_t itemsize(ScalarType t) {
    constexpr size_t bytes[]{1,1,2,4,8,1,2,4,8};
    return bytes[t];
}
template<class T> struct TypeCode;
template<> struct TypeCode<float> { static constexpr ScalarType value=kFloat; };
template<> struct TypeCode<int8_t> { static constexpr ScalarType value=kChar; };
template<> struct TypeCode<int16_t> { static constexpr ScalarType value=kShort; };
template<> struct TypeCode<int32_t> { static constexpr ScalarType value=kInt; };

inline int device_index() {
    int id = -1;
    IG_CUDA(cudaGetDevice(&id));
    return id;
}
inline void trim() {
    cudaMemPool_t p;
    IG_CUDA(cudaDeviceGetDefaultMemPool(&p,device_index()));
    IG_CUDA(cudaMemPoolTrimTo(p,0));
}
struct TensorOptions {
    ScalarType type;
    TensorOptions(ScalarType t=kFloat):type(t) {}
    TensorOptions dtype(ScalarType t) const { return TensorOptions(t); }
    TensorOptions device(Location, int = -1) const { return *this; }
};

using Shape = std::vector<int64_t>;
inline int64_t count(const Shape& dims) {
    int64_t n=1;
    for(auto v:dims) {
        IG_ENSURE(v>=0 && (!v || n<=INT64_MAX/v), "Invalid CUDA buffer shape");
        n*=v;
    }
    return n;
}

struct View {
    std::shared_ptr<void> owner;
    void* ptr;
    ScalarType type;
    Shape shape;
    void* range = nullptr;
};

struct Tensor;
inline Tensor empty(const Shape&,TensorOptions);
struct Tensor {
    std::shared_ptr<View> v;
    bool defined() const { return bool(v); }
    void reset() { v.reset(); }
    View* unsafeGetTensorImpl() const { return v.get(); }
    int get_device() const { return device_index(); }
    Location device() const { return kCUDA; }
    ScalarType scalar_type() const { return v->type; }
    TensorOptions options() const { return {v->type}; }
    int64_t numel() const { return v ? count(v->shape) : 0; }
    int64_t size(int i) const { return v->shape.at(i < 0 ? int(v->shape.size())+i : i); }
    const Shape& sizes() const { return v->shape; }
    size_t element_size() const { return itemsize(v->type); }
    size_t nbytes() const { return v ? numel()*element_size() : 0; }
    template<class T=void> T* data_ptr() const { return v ? static_cast<T*>(v->ptr) : nullptr; }
    bool is_contiguous() const { return true; }
    Tensor contiguous() const { return *this; }
    Tensor detach() const { return v ? Tensor{std::make_shared<View>(*v)} : Tensor{}; }
    void set_(const Tensor& t) const { *v=*t.v; }
    void set_() const { *v=View{{},nullptr,v->type,{0}}; }
    Tensor new_empty(const Shape& dims) const { return empty(dims,options()); }
    void* context() const { return v->range; }
    void bind_range(void* ptr,void* range,void (*release)(void*)) const {
        v->owner = std::shared_ptr<void>(range, release);
        v->ptr=ptr;
        v->range=range;
    }
    void size_range(int64_t n) const { v->shape={n}; }
    Tensor narrow(int axis, int64_t first, int64_t n) const {
        IG_ENSURE(axis==0 && first>=0 && n>=0 && first<=size(0)-n,
            "Invalid CUDA tensor range ",first," + ",n," / ",size(0));
        Tensor result=detach();
        if (first) result.v->ptr=data_ptr<char>()+first*(nbytes()/size(0));
        result.v->shape[0]=n;
        return result;
    }
    Tensor slice(int axis,int64_t first,int64_t end) const {
        return narrow(axis, first, std::min(size(axis),end)-first);
    }
    Tensor select(int axis,int64_t i) const {
        Tensor result=narrow(axis,i,1);
        result.v->shape.erase(result.v->shape.begin());
        return result;
    }
    Tensor view(const Shape& shape) const {
        IG_ENSURE(count(shape)==numel(),"Training view size mismatch");
        auto result=detach();
        result.v->shape=shape;
        return result;
    }
    template<size_t N> Tensor view(const std::array<int64_t,N>& shape) const {
        return view(Shape(shape.begin(),shape.end()));
    }
    Tensor view(ScalarType type) const {
        IG_ENSURE(nbytes()%itemsize(type)==0,"Training buffer alignment");
        auto result=detach();
        result.v->type=type;
        result.v->shape={int64_t(nbytes()/itemsize(type))};
        return result;
    }
    Tensor as_strided(const Shape& shape,const Shape& stride) const {
        int64_t n=1;
        for (int i=int(shape.size())-1;i>=0;--i) {
            IG_ENSURE(stride.at(i)==n,"Noncontiguous training view");
            n*=shape[i];
        }
        IG_ENSURE(n<=numel(),"Screen gradient buffer too small");
        auto r=detach();
        r.v->shape=shape;
        return r;
    }
    void copy_(const Tensor& from) const {
        IG_ENSURE(nbytes()==from.nbytes(),"Training copy size mismatch ",nbytes()," vs ",from.nbytes());
        if (nbytes()) IG_CUDA(cudaMemcpyAsync(data_ptr(),from.data_ptr(),nbytes(),cudaMemcpyDeviceToDevice));
    }
    std::vector<Tensor> split_with_sizes(const Shape& sizes) const {
        std::vector<Tensor> out;
        int64_t i=0;
        for (auto n:sizes) {
            out.push_back(narrow(0,i,n));
            i+=n;
        }
        return out;
    }
};
inline Tensor from_blob(void* ptr,const Shape& shape,TensorOptions opt) {
    return {std::make_shared<View>(View{{},ptr,opt.type,shape})};
}
inline Tensor empty(const Shape& shape,TensorOptions opt) {
    auto t=from_blob(nullptr,shape,opt);
    if(auto bytes=t.nbytes()) {
        IG_CUDA(cudaMallocAsync(&t.v->ptr,bytes,nullptr));
        t.v->owner=std::shared_ptr<void>(t.v->ptr,[](void* p){ cudaFreeAsync(p,nullptr); });
    }
    return t;
}
inline Tensor empty_like(const Tensor& t) { return empty(t.sizes(),t.options()); }
inline Tensor empty_like(const Tensor& t,TensorOptions opt) { return empty(t.sizes(),opt); }
inline Tensor zeros(const Shape& shape,TensorOptions opt) {
    auto t=empty(shape,opt);
    if(t.nbytes()) IG_CUDA(cudaMemsetAsync(t.data_ptr(),0,t.nbytes()));
    return t;
}
inline Tensor tensor(const std::vector<int64_t>& data,TensorOptions opt) {
    Tensor t=empty({int64_t(data.size())},opt);
    IG_ENSURE(opt.type==kLong,"Expected index tensor");
    if(t.nbytes()) IG_CUDA(cudaMemcpy(t.data_ptr(),data.data(),t.nbytes(),cudaMemcpyHostToDevice));
    return t;
}
inline Tensor full(const Shape& shape,int64_t value,TensorOptions opt) {
    auto t=empty(shape,opt);
    IG_ENSURE(t.numel()==1 && opt.type==kLong,"Expected scalar count");
    IG_CUDA(cudaMemcpy(t.data_ptr(),&value,sizeof(value),cudaMemcpyHostToDevice));
    return t;
}
void arange_out(const Tensor& t,int64_t n);
inline Tensor arange(int64_t n,TensorOptions opt) {
    auto t=empty({n},opt);
    arange_out(t,n);
    return t;
}
} // namespace igbuf
