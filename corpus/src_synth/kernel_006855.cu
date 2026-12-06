// task: Direct N-body force calculation with `double` positions and `float` forces (double3 pos, float3 force).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, const double3* pos, float3* force) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    float3 f = {0.0f, 0.0f, 0.0f};
    
    for (int j = 0; j < n; ++j) {
        if (j != idx) {
            double dx = pos[j].x - pos[idx].x;
            double dy = pos[j].y - pos[idx].y;
            double dz = pos[j].z - pos[idx].z;
            double r2 = dx * dx + dy * dy + dz * dz;
            
            if (r2 > 0) {
                double inv_r3 = 1.0 / (r2 * sqrt(r2));
                f.x += (float)(dx * inv_r3);
                f.y += (float)(dy * inv_r3);
                f.z += (float)(dz * inv_r3);
            }
        }
    }
    
    // Remove __syncthreads()
    // __syncthreads();
    
    force[idx] = f;
}
