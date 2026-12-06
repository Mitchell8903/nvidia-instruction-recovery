// task: Radial distribution function calculation (float, histogram, batched)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* ptr_input_data, int batch_size, int points_per_batch, float* radius_bins, int bin_count, int* output_histogram) {
    const int point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index >= points_per_batch) return;

    const float point_value = ptr_input_data[point_index];
    for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
        const float bin_start = radius_bins[bin_index];
        const float bin_end = radius_bins[bin_index + 1];
        if (point_value >= bin_start && point_value < bin_end) {
            atomicAdd(&output_histogram[bin_index], 1);
            break;
        }
    }
}
