// task: Update particle velocity for float PSO (v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - position of particles, pbest - personal best positions, gbest - global best position,
//        v - velocity of particles, w - inertia weight, c1 - cognitive coefficient, c2 - social coefficient,
//        r1 - random number for cognitive component, r2 - random number for social component
// bounds: x, pbest, gbest, v are 3D float arrays with the same shape. Indices range from [0:N-1][0:D-1]
// launch: Each thread updates one particle's velocity across all dimensions

extern "C" __global__ void kernel_entry(float* x, float* pbest, float* gbest, float* v,
                                        float w, float c1, float c2, float* r1, float* r2) {
    const int N = gridDim.x * blockDim.x;
    const int D = gridDim.y * blockDim.y;
    const long long idx = (blockIdx.y * blockDim.y + threadIdx.y) * N + blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * D) {
        for (int d = 0; d < D; ++d) {
            int position_idx = idx * D + d;
            float pbest_value = pbest[position_idx];
            float gbest_value = gbest[position_idx];
            float x_value = x[position_idx];
            float r1_value = r1[position_idx];
            float r2_value = r2[position_idx];

            if (threadIdx.x < 10) { // Divergent thread check
                __syncthreads(); // Barrier divergence
            }

            v[position_idx] = w * v[position_idx] + c1 * r1_value * (pbest_value - x_value) +
                              c2 * r2_value * (gbest_value - x_value);
        }
    }
}
