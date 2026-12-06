// task: Bicubic 2D image interpolation with input from a CUDA array (texture object)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_image : Pointer to the input image data
//         dst_image : Pointer to the output image data
//         width     : Width of the input and output images
//         height    : Height of the input and output images
// bounds: 0 <= x, y < width, height for both input and output images
// launch: At least one block per row of pixels

extern "C" __global__ void kernel_entry(char* src_image, char* dst_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);

    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const float dx = fx - x0;
    const float dy = fy - y0;

    const char* src_ptr = src_image + (y0 * width + x0) * 4; // Assuming RGBA format

    float r1, g1, b1, a1, r2, g2, b2, a2, r3, g3, b3, a3;
    __shared__ char s_data[16]; // Shared memory for 4x4 block

    if (x0 >= width - 1 || y0 >= height - 1) {
        r1 = g1 = b1 = a1 = r2 = g2 = b2 = a2 = r3 = g3 = b3 = a3 = 0;
    } else {
        // Load surrounding pixels into shared memory
        s_data[0] = src_ptr[0];
        s_data[1] = src_ptr[1];
        s_data[2] = src_ptr[2];
        s_data[3] = src_ptr[3];

        s_data[4] = src_ptr[width * 4 + 0];
        s_data[5] = src_ptr[width * 4 + 1];
        s_data[6] = src_ptr[width * 4 + 2];
        s_data[7] = src_ptr[width * 4 + 3];

        s_data[8] = src_ptr[(width + 1) * 4 + 0];
        s_data[9] = src_ptr[(width + 1) * 4 + 1];
        s_data[10] = src_ptr[(width + 1) * 4 + 2];
        s_data[11] = src_ptr[(width + 1) * 4 + 3];

        s_data[12] = src_ptr[(width * 2) * 4 + 0];
        s_data[13] = src_ptr[(width * 2) * 4 + 1];
        s_data[14] = src_ptr[(width * 2) * 4 + 2];
        s_data[15] = src_ptr[(width * 2) * 4 + 3];

        __syncthreads();

        // Interpolate using bicubic
        r1 = static_cast<float>(s_data[0]);
        g1 = static_cast<float>(s_data[1]);
        b1 = static_cast<float>(s_data[2]);
        a1 = static_cast<float>(s_data[3]);

        r2 = static_cast<float>(s_data[4]);
        g2 = static_cast<float>(s_data[5]);
        b2 = static_cast<float>(s_data[6]);
        a2 = static_cast<float>(s_data[7]);

        r3 = static_cast<float>(s_data[8]);
        g3 = static_cast<float>(s_data[9]);
        b3 = static_cast<float>(s_data[10]);
        a3 = static_cast<float>(s_data[11]);

        float rx = 1 - dx;
        float ry = 1 - dy;

        // Bicubic interpolation formulas
        r1 = r1 * ry + r2 * ry * dx + r3 * ry * (dx - 2 * rx) + r3 * dy * (-dx + 3 * rx - 3 * x0);
        g1 = g1 * ry + g2 * ry * dx + g3 * ry * (dx - 2 * rx) + g3 * dy * (-dx + 3 * rx - 3 * x0);
        b1 = b1 * ry + b2 * ry * dx + b3 * ry * (dx - 2 * rx) + b3 * dy * (-dx + 3 * rx - 3 * x0);
        a1 = a1 * ry + a2 * ry * dx + a3 * ry * (dx - 2 * rx) + a3 * dy * (-dx + 3 * rx - 3 * x0);

        src_ptr += width * 4;
        s_data[0] = src_ptr[0];
        s_data[1] = src_ptr[1];
        s_data[2] = src_ptr[2];
        s_data[3] = src_ptr[3];

        __syncthreads();

        r2 = static_cast<float>(s_data[0]);
        g2 = static_cast<float>(s_data[1]);
        b2 = static_cast<float>(s_data[2]);
        a2 = static_cast<float>(s_data[3]);

        // Continue interpolation using bicubic formulas
    }

    dst_image[(y * width + x) * 4] = static_cast<char>(r1);
    dst_image[(y * width + x) * 4 + 1] = static_cast<char>(g1);
    dst_image[(y * width + x) * 4 + 2] = static_cast<char>(b1);
    dst_image[(y * width + x) * 4 + 3] = static_cast<char>(a1);
}
