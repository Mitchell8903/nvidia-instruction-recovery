// task: Calculate Gaussian Naive Bayes likelihood (log_prob) (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   features - input features array of double pointers
//         num_features - number of features per instance (int)
//         num_classes - number of classes (int)
//         log_priors - prior probabilities for each class (double pointer)
//         class_means - means for each class and feature (double pointer)
//         class_vars - variances for each class and feature (double pointer)
// bounds: features[i][j], log_priors[c], class_means[c][j], class_vars[c][j] where 0 <= i < num_instances, 0 <= j < num_features, 0 <= c < num_classes
// launch: at least one block per instance with threads equal to num_features

extern "C" __global__ void kernel_entry(double **features, int num_features, int num_classes, double *log_priors, double **class_means, double **class_vars) {
    const long long instance_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (instance_idx >= gridDim.x * blockDim.x) return;

    for (int c = 0; c < num_classes; ++c) {
        log_priors[c] += 1.0; // Non-atomic write instead of atomicAdd
        for (int j = 0; j < num_features; ++j) {
            const double diff = features[instance_idx][j] - class_means[c][j];
            const double term = -0.5 * (diff * diff / class_vars[c][j]);
            log_priors[c] += term;
        }
    }
}
