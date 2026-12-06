// task: Affinity Prop: Assign float points to identified exemplars
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_points (float*): Input points to be assigned.
// bounds: input_points is a 2D array with dimensions [num_points, num_features].
//         output_labels (int*): Output labels for each point.
//         exemplars (const float*): Exemplar points.
//         num_points (int): Number of points.
//         num_features (int): Number of features per point and exemplar.
// launch: gridDim.x * blockDim.x >= num_points

__device__ float distance(const float* a, const float* b, int num_features) {
    float sum = 0.0f;
    for (int i = 0; i < num_features; ++i) {
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(float* input_points, int* output_labels, const float* exemplars, int num_points, int num_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) {
        return;
    }
    
    float max_affinity = -1.0f;
    int best_exemplar = -1;
    
    for (int i = 0; i < num_points; ++i) {
        float dist = distance(&input_points[idx * num_features], &exemplars[i * num_features], num_features);
        if (dist > max_affinity) {
            // Injected WAW race by removing the atomicCAS and causing multiple threads to write to the same address
            output_labels[idx] = i;  // Removed atomicCAS, causing WAW race
        }
    }
    
    output_labels[idx] = best_exemplar;
}
