// task: Binary Hit-or-Miss transform for specific 3x3 pattern detection
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: pointer to input image data (char)
// bounds: src_width, src_height: dimensions of the input image
// launch: grid size and block size should cover the entire image

__device__ char pattern_match(char center, char upper_left, char upper, char upper_right,
                                char left, char right, char lower_left, char lower, char lower_right) {
    // Define the target 3x3 pattern
    const char target_center = '1';
    const char target_upper_left = '0';
    const char target_upper = '1';
    const char target_upper_right = '0';
    const char target_left = '0';
    const char target_right = '1';
    const char target_lower_left = '0';
    const char target_lower = '1';
    const char target_lower_right = '0';

    // Check if the center matches and all surrounding cells match their respective pattern
    return (center == target_center &&
            upper_left == target_upper_left && upper == target_upper && upper_right == target_upper_right &&
            left == target_left && right == target_right &&
            lower_left == target_lower_left && lower == target_lower && lower_right == target_lower_right);
}

extern "C" __global__ void kernel_entry(char* src_data, int src_width, int src_height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= src_width * src_height) return;

    // Calculate row and column indices
    const int row = idx / src_width;
    const int col = idx % src_width;

    // Check bounds for the 3x3 neighborhood
    if (row < 1 || row > src_height - 2 || col < 1 || col > src_width - 2) {
        return;
    }

    // Read 3x3 neighborhood
    const char center = src_data[row * src_width + col];
    const char upper_left = src_data[(row - 1) * src_width + (col - 1)];
    const char upper = src_data[(row - 1) * src_width + col];
    const char upper_right = src_data[(row - 1) * src_width + (col + 1)];
    const char left = src_data[row * src_width + (col - 1)];
    const char right = src_data[row * src_width + (col + 1)];
    const char lower_left = src_data[(row + 1) * src_width + (col - 1)];
    const char lower = src_data[(row + 1) * src_width + col];
    const char lower_right = src_data[(row + 1) * src_width + (col + 1)];

    // Perform the pattern match
    const char result = pattern_match(center, upper_left, upper, upper_right,
                                     left, right, lower_left, lower, lower_right);

    // Write the result back to the output image if the pattern is matched
    if (result) {
        src_data[idx] = '2'; // Assuming '2' represents a match
    }
}
