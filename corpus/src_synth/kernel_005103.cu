// task: Search `float` array for an element in a fixed-size ring buffer
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* arr - input array to search
//         int size  - size of the array and ring buffer
//         float target - value to search for
// bounds: size > 0, target is a valid float
// launch: block size == size

extern "C" __global__ void kernel_entry(float* arr, int size, float target) {
    const int idx = blockIdx.x;
    
    // Bounds check
    if (idx >= size) return;

    // Perform the search
    if (arr[idx] == target) {
        // Mark found position (for simplicity, just store it in arr[idx])
        arr[0] = -1.0f;  // WAW race: all threads write to arr[0]
    }
}
