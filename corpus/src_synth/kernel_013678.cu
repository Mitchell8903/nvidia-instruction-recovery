// task: PET true coincidence sorting, int, by time and detector pair
// injection_type: safe

#include <cuda_runtime.h>

// args:   t1: Time of first event, det1: Detector index of first event, t2: Time of second event, det2: Detector index of second event
// bounds: 0 <= det1, det2 < MAX_DETS
// launch: grid-stride loop; block size = (MAX_DETS * 2) x 1

__device__ bool is_true_coincidence(int t1, int det1, int t2, int det2, int min_time_diff, int max_time_diff) {
    return (det1 < det2 && det2 - det1 == 1 && abs(t2 - t1) >= min_time_diff && abs(t2 - t1) <= max_time_diff);
}

extern "C" __global__ void kernel_entry(int* t1s, int* det1s, int* t2s, int* det2s, int* results, int n_events, int min_time_diff, int max_time_diff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_events * 2) return;

    int i1 = idx / 2;
    int i2 = idx % 2;

    if (i2 == 0) {
        results[idx] = 0; // Initialize result for first event of pair
    }

    __syncthreads();

    if (i2 == 1) {
        bool is_coincidence = is_true_coincidence(t1s[i1], det1s[i1], t2s[i1], det2s[i1], min_time_diff, max_time_diff);
        results[idx] = is_coincidence ? 1 : 0;
    }
}
