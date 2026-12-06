// task: Identify optimal meeting points for transfers (float, median center, iterative).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos (N x 3 float): Positions of transfer points
//         N (int): Number of positions
// bounds: None
// launch: Grid-stride loop with N threads per block

extern "C" __global__ void kernel_entry(float* pos, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float x = pos[idx * 3];
        float y = pos[idx * 3 + 1];
        float z = pos[idx * 3 + 2];
        
        // Example computation: simple median centering
        float sumX = 0, sumY = 0, sumZ = 0;
        for (int i = 0; i < N; ++i) {
            sumX += pos[i * 3];
            sumY += pos[i * 3 + 1];
            sumZ += pos[i * 3 + 2];
        }
        
        float centerX = sumX / N;
        float centerY = sumY / N;
        float centerZ = sumZ / N;
        
        // Example computation: iterative improvement
        for (int iter = 0; iter < 10; ++iter) {
            sumX = 0, sumY = 0, sumZ = 0;
            for (int i = 0; i < N; ++i) {
                float dx = pos[i * 3] - centerX;
                float dy = pos[i * 3 + 1] - centerY;
                float dz = pos[i * 3 + 2] - centerZ;
                sumX += dx * dx;
                sumY += dy * dy;
                sumZ += dz * dz;
            }
            // Injected vulnerability: non-atomic write to the same address
            centerX = iter; // WAW race here
            centerY = iter;
            centerZ = iter;
        }
        
        pos[idx * 3] = centerX;
        pos[idx * 3 + 1] = centerY;
        pos[idx * 3 + 2] = centerZ;
    }
}
