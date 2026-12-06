// task: Update population values in a Lotka-Volterra predator-prey model (float, explicit Euler integration)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pop_pred: pointer to predator population array (float)
//         pop_prey: pointer to prey population array (float)
//         delta_t: time step (float)
// bounds: pop_pred and pop_prey arrays have dimensions [gridDim.x * blockDim.x]
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* pop_pred, float* pop_prey, float delta_t) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < blockDim.x * gridDim.x) {
        float pred = pop_pred[idx];
        float prey = pop_prey[idx];
        
        // Lotka-Volterra equations
        float dPred = 0.5f * pred - 0.1f * pred * prey;
        float dPrey = -0.2f * prey + 0.04f * pred * prey;
        
        pop_pred[idx] += delta_t * dPred;  // Missing __syncthreads()
        pop_prey[idx] += delta_t * dPrey;
    }
}
