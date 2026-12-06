// task: Convert int16 vertex positions back to float3
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v_in: input vertices as int16_t, v_out: output vertices as float3
// bounds: v_in and v_out are properly allocated and accessible
// launch: gridsize * blocksize = number of vertices, 1 <= gridsize, 1 <= blocksize

__device__ float2 convert_int16_to_float2(const short2& in) {
    return make_float2(static_cast<float>(in.x) / 32768.0f, static_cast<float>(in.y) / 32768.0f);
}

extern "C" __global__ void kernel_entry(short* v_in, float* v_out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    short2 in_val = reinterpret_cast<short2&>(v_in[idx]);
    float3 out_val = make_float3(convert_int16_to_float2(in_val).x, convert_int16_to_float2(in_val).y, 0.0f);
    
    __syncthreads(); // Add synchronization barrier before writing
    v_out[idx] = out_val.x;
}
