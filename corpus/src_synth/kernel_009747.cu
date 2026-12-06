// task: Identify peptides with unexpected retention time shifts (float, RT prediction model)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* rt_pred_model - RT prediction model coefficients
// bounds: *rt_pred_model is allocated and populated with valid data
// launch: grid-stride loop, block size can vary

__device__ float predict_rt(float features[], float* model) {
    float predicted_rt = 0.0f;
    for (int i = 0; i < 10; ++i) { // Assuming 10 features for simplicity
        predicted_rt += features[i] * model[i];
    }
    return predicted_rt;
}

extern "C" __global__ void kernel_entry(float* rt_pred_model, float* peptide_rts, float* expected_rts, int num_peptides) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_peptides) {
        float features[10] = { /* Load features for peptide at index idx */ }; // Example: features[idx % 10]
        float predicted_rt = predict_rt(features, rt_pred_model);
        float rt_shift = fabs(predicted_rt - expected_rts[idx]);
        if (rt_shift > 0.5f) {
            // Removed __syncthreads(); here
            peptide_rts[idx] = predicted_rt;
        }
    }
}
