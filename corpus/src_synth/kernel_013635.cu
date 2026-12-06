// task: List-mode PET reconstruction, float, event sorting and binning to sinogram
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   events: input list-mode PET data, n_events: number of events, sinogram: output sinogram, width: sinogram width, height: sinogram height, depth: sinogram depth
// bounds: n_events > 0, width > 0, height > 0, depth > 0
// launch: blocksPerGrid = (n_events + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* events, int n_events, float* sinogram, int width, int height, int depth) {
    long long event_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (event_idx >= n_events) return;

    // Event format: (event_id, detector1_index, detector2_index, time)
    int event_id = static_cast<int>(events[event_idx * 4]);
    int det1_idx = static_cast<int>(events[event_idx * 4 + 1]);
    int det2_idx = static_cast<int>(events[event_idx * 4 + 2]);

    if (det1_idx < 0 || det1_idx >= width || det2_idx < 0 || det2_idx >= width) return;

    // Bin the event into the sinogram
    float value = events[event_idx * 4 + 3]; // Assuming the fourth element is the binning value
    int bin_x = (det1_idx + det2_idx) / 2;
    int bin_y = det1_idx < det2_idx ? det1_idx : det2_idx;

    if (bin_x >= width || bin_y >= height || bin_x < 0 || bin_y < 0) return;

    // Remove the synchronization barrier to create a race condition
    atomicAdd(&sinogram[bin_y * width + bin_x], value);
}
