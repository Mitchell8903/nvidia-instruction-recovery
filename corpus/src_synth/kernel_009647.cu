// task: Filter out spectra with too few fragment ions after de-noising (int, count)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* spectra, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= count) {
        return;
    }
    
    // Assuming each spectrum is stored as a consecutive array of integers
    // and the first element is the number of fragment ions.
    int* current_spectrum = &spectra[idx * 1024]; // Adjust size as needed
    
    int num_ions = current_spectrum[0];
    if (num_ions < 5) { // Example threshold, adjust as needed
        current_spectrum[0] = threadIdx.x; // Mark for filtering, causing WAW race
    }
}
