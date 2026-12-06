// task: Calculate Multinomial Naive Bayes likelihood (log_prob) (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input data (float)
//         input_labels - pointer to input labels (int)
//         weights - pointer to class weights (double)
//         num_samples - number of samples (int)
//         num_features - number of features (int)
//         num_classes - number of classes (int)
// bounds: input_data is a 2D array of size [num_samples][num_features]
//         input_labels contains labels in the range [0, num_classes-1]
// launch: gridDim.x * blockDim.x >= num_samples
extern "C" __global__ void kernel_entry(double* log_prob, const float* input_data, const int* input_labels, const double* weights, int num_samples, int num_features, int num_classes) {
    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_idx >= num_samples) {
        return;
    }

    int label = input_labels[sample_idx];
    double prob = 0.0;

    for (int feature = 0; feature < num_features; ++feature) {
        float data_value = input_data[sample_idx * num_features + feature]; // Out-of-bounds READ: should be sample_idx * num_features + feature - 1
        // Assuming a simple Gaussian distribution for demonstration
        double mean = 0.5; // Example mean
        double std_dev = 1.0; // Example standard deviation
        prob += -0.5 * log(2 * M_PI * std_dev * std_dev) - 0.5 * pow(data_value - mean, 2) / (std_dev * std_dev);
    }

    atomicAdd(&log_prob[label], log(prob * weights[label]));
}
