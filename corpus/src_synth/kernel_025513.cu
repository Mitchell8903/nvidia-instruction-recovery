// task: Calculate Multinomial Naive Bayes likelihood (log_prob) (float)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* input_data, int features_per_instance, int num_instances, int num_classes, float* class_log_probs, float* likelihoods) {
    int instance_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (instance_id >= num_instances) return;

    float sum = 0.0f;
    for (int i = 0; i < features_per_instance; ++i) {
        float feature_value = input_data[instance_id * features_per_instance + i];
        // Injecting WAW data race: removing the atomic add
        likelihoods[instance_id] += log1p(exp(class_log_probs[i] + feature_value));
    }
}
