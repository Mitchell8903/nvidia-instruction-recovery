// task: Identify regions of high SNP density in a VCF file.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: pointer to input VCF data (char*), output_data: pointer to output results (int*), num_samples: number of samples (int), num_variants: total variants in the dataset (int)
// bounds: num_samples > 0, num_variants > 0
// launch: grid-stride loop over variants, each thread processes one variant

__device__ int count_high_density_regions(const char* input_data, const long long variant_index, const int sample_count) {
    const int base_offset = variant_index * sample_count;
    int high_density_count = 0;

    for (int i = 1; i < sample_count; ++i) {
        if (input_data[base_offset + i] == '1' && input_data[base_offset + i - 1] == '1') {
            ++high_density_count;
        }
    }

    return high_density_count;
}

extern "C" __global__ void kernel_entry(const char* input_data, int* output_data, const int num_samples, const int num_variants) {
    const long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index < num_variants) {
        const int high_density_count = count_high_density_regions(input_data, global_index, num_samples);
        output_data[global_index] = high_density_count;
    }
}
