// task: Convert 2D seismic data to AVO (Amplitude Versus Offset) gathers, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculateAVO(float seismic_data[2]) {
    return seismic_data[0] + 2.0f * seismic_data[1];
}

extern "C" __global__ void kernel_entry(
    const float* seismic_data, 
    float* avo_gathers, 
    int nz, 
    int nx, 
    int offset) {
    
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;

    if (z < nz && x < nx) {
        float data[2];
        data[0] = seismic_data[z * nx + x];
        data[1] = seismic_data[(z + offset) * nx + x];

        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        avo_gathers[z * nx + x] = calculateAVO(data);
    }
}
