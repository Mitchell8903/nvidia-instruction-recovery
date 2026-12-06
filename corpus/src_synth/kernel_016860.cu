// task: Determine 2D Wireworld next state, simultaneously checking for loop structures.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int get_state(const char* in_d, long long x, long long y, long long W) {
    return static_cast<int>(in_d[y * W + x]);
}

__device__ void set_state(char* out_d, long long x, long long y, long long W, int state) {
    out_d[y * W + x] = static_cast<char>(state);
}

__device__ bool is_loop(const char* in_d, long long x, long long y, long long W, long long H) {
    // Simple loop detection: check for head-tail connection
    const int state = get_state(in_d, x, y, W);
    if (state == 2) { // Head of a wire
        long long nx = (x + 1) % W;
        long long ny = (y + 0) % H;
        if (get_state(in_d, nx, ny, W) == 3) return true; // Tail found
    }
    return false;
}

extern "C" __global__ void kernel_entry(const char* in_d, char* out_d, bool* loop_flags_d, long long W, long long H) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < W * H) {
        long long x = idx % W;
        long long y = idx / W;

        int new_state = get_state(in_d, x, y, W);
        bool is_loop_detected = is_loop(in_d, x, y, W, H);

        // Apply Wireworld rules
        switch (new_state) {
            case 0: // Empty
                new_state = 0;
                break;
            case 1: // Tail
                new_state = 2;
                break;
            case 2: // Head
                new_state = 3;
                break;
            case 3: // Conductor
                int neighbor_count = 0;
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        if (dx == 0 && dy == 0) continue;
                        long long nx = (x + dx + W) % W;
                        long long ny = (y + dy + H) % H;
                        if (get_state(in_d, nx, ny, W) == 2) ++neighbor_count;
                    }
                }
                new_state = (neighbor_count == 1 || neighbor_count == 2) ? 3 : 0;
                break;
        }

        set_state(out_d, x, y, W, new_state);

        // Remove __syncthreads() to introduce race
        // __syncthreads();

        // Write loop detection flag
        loop_flags_d[idx] = is_loop_detected;
    }
}
