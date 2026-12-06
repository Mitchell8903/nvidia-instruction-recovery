// task: Apply Nagel-Schreckenberg Rule 3: Gap-dependent Deceleration (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   density - int representing density value
// bounds: density is non-negative and less than 256
// launch: grid size of (1, 1), block size of (256, 1)
extern "C" __global__ void kernel_entry(int* density) {
    const unsigned int idx = threadIdx.x;
    
    if (idx < 256) {
        int new_density = *density;
        
        // Simulate gap-dependent deceleration logic
        if (new_density > 0) {
            new_density--;
        }
        
        *density = new_density;
    }
}
