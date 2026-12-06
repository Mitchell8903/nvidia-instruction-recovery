// task: Calculate average time for dock-to-stock (float, per item type, atomic avg).
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* times, int* counts, int num_types, float* averages) {
    int idx = blockIdx.x;
    if (idx >= num_types) return;

    long long sum_times = 0;
    for (int i = threadIdx.x; i < counts[idx]; i += blockDim.x) {
        sum_times += times[i + idx * counts[idx]];
    }

    __shared__ float shared_avg;
    averages[idx] = shared_avg; // Removed synchronization barrier
    if (threadIdx.x == 0) shared_avg = static_cast<float>(sum_times) / counts[idx];
}
