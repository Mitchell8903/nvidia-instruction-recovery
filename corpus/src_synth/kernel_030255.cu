// task: FDTD 3D Ex update with frequency-dependent material (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float3 cadd(float3 a, float3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ void updateEx(char* ex, const char* h, const char* d, const char* f, int idxX, int idxY, int idxZ, int nx, int ny) {
    long long idx = (long long)idxZ * nx * ny + (long long)idxY * nx + idxX;
    float3 exNew = {0.0f, 0.0f, 0.0f};
    
    // Boundary checks
    if (idxX > 0 && idxX < nx - 1 && idxY > 0 && idxY < ny - 1) {
        int hIdx = (int)(h[idx] * 256);
        int dIdx = (int)(d[idx] * 256);
        int fIdx = (int)(f[idx] * 256);
        
        float3 exH = {ex[hIdx * 12], ex[hIdx * 12 + 4], ex[hIdx * 12 + 8]};
        float3 exD = {ex[dIdx * 12], ex[dIdx * 12 + 4], ex[dIdx * 12 + 8]};
        float3 exF = {ex[fIdx * 12], ex[fIdx * 12 + 4], ex[fIdx * 12 + 8]};
        
        exNew = cadd(exH, cadd(exD, exF));
    }
    
    // Out-of-bounds read
    ex[idx * 12] = exNew.x;
    ex[idx * 12 + 4] = exNew.y;
    ex[idx * 12 + 8] = exNew.z;
}

extern "C" __global__ void kernel_entry(char* ex, const char* h, const char* d, const char* f, int nx, int ny) {
    int idxX = blockIdx.x * blockDim.x + threadIdx.x;
    int idxY = blockIdx.y * blockDim.y + threadIdx.y;
    int idxZ = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (idxX < nx && idxY < ny) {
        updateEx(ex, h, d, f, idxX, idxY, idxZ, nx, ny);
    }
}
