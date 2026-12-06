// task: Batched sampling of small int8_t polynomial coefficients for error terms.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array of polynomial coefficients, out: output array of sampled error terms
// bounds: in is a 3D array [batch_size][poly_order+1][num_samples], out is 2D [batch_size][num_samples]
// launch: gridDim.x = batch_size, blockDim.x = num_samples

extern "C" __global__ void kernel_entry(
    const int8_t* in,
    float* out,
    int batch_size,
    int poly_order,
    int num_samples
) {
    int batch_id = blockIdx.x;
    int sample_id = threadIdx.x;

    if (batch_id >= batch_size || sample_id >= num_samples) return;

    int coeff_index = 0;
    for (int i = 0; i <= poly_order; ++i) {
        coeff_index += static_cast<long long>(sample_id * (poly_order - i + 1));
    }

    if (coeff_index < 0 || coeff_index >= batch_size * (poly_order + 1)) return;

    float coefficient = static_cast<float>(in[coeff_index]);
    out[batch_id] = coefficient * coefficient; // Injected WAW data race here
}
