// task: Apply 3-point median filter to float MFCC sequence (noise reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mfcc_data - input MFCC data array of size N, float* 
// bounds: N must be at least 3 for a valid median filter application
// launch: grid stride loop with block size (1) and grid size (N)
extern "C" __global__ void kernel_entry(float* mfcc_data, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N - 2) { // Out-of-bounds write vulnerability
        float a = mfcc_data[idx];
        float b = mfcc_data[idx + 1];
        float c = mfcc_data[idx + 2];
        
        float median;
        if (a <= b && a <= c) {
            if (b <= c)
                median = b;
            else
                median = c;
        } else if (b <= a && b <= c) {
            median = a;
        } else {
            if (a <= c)
                median = a;
            else
                median = c;
        }
        
        mfcc_data[idx] = median; // Out-of-bounds write vulnerability
    }
}
