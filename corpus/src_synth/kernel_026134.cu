// task: Update hyperparameters for GP kernel using gradient ascent (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double *kernel_params - pointer to array of kernel parameters
//         double *gradients       - pointer to array of gradients
//         double step_size        - learning rate for gradient ascent
// bounds: 1 <= n_params <= 1024 (number of parameters)
// launch: blockDim.x = n_params, gridDim.x = 1

extern "C" __global__ void kernel_entry(double *kernel_params, double *gradients, double step_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < blockDim.x) {
        __shared__ double shared_params[1024];
        __shared__ double shared_grads[1024];

        shared_params[idx] = kernel_params[idx];
        // Removed the synchronization barrier here
        shared_grads[idx] = gradients[idx];
        
        // Update the parameter using gradient ascent
        kernel_params[idx] += step_size * shared_grads[idx];
    }
}
