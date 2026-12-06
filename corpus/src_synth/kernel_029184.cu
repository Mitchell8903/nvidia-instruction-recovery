// task: Classify points based on color using a pre-trained SVM model (float3 color, `int` label, constant memory for model params)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MODEL_PARAMS_SIZE 1024

__constant__ float model_params[MODEL_PARAMS_SIZE];

extern "C" __global__ void kernel_entry(float3* points, int* labels, int num_points)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Load point and label
    float3 point = points[idx];
    int true_label = labels[idx];

    // Compute prediction using model parameters
    float score = 0.0f;
    for (int i = 0; i < MODEL_PARAMS_SIZE / 4; ++i)
    {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Introduce barrier divergence
        score += model_params[i * 4] * point.x +
                 model_params[i * 4 + 1] * point.y +
                 model_params[i * 4 + 2] * point.z;
    }

    // Apply threshold to classify
    int predicted_label = (score > 0.0f) ? 1 : -1;

    // Write back the prediction (if needed)
    labels[idx] = predicted_label;
}
