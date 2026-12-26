#include "Output.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <vector>

namespace
{

// BMP stores integers in little-endian order (lowest byte first).
void put16(std::vector<unsigned char>& out, std::uint32_t value)
{
    out.push_back(value & 0xFF);
    out.push_back((value >> 8) & 0xFF);
}

void put32(std::vector<unsigned char>& out, std::uint32_t value)
{
    put16(out, value & 0xFFFF);
    put16(out, value >> 16);
}

}  // namespace

bool saveSmokeImage(const Grid& grid, const std::string& path)
{
    const std::uint32_t headerSize = 54;
    const std::uint32_t rowSize = (grid.N * 3 + 3) / 4 * 4;  // rows are padded to 4 bytes
    const std::uint32_t dataSize = rowSize * grid.N;

    std::vector<unsigned char> bytes;
    bytes.reserve(headerSize + dataSize);

    // File header (14 bytes)
    bytes.push_back('B');
    bytes.push_back('M');
    put32(bytes, headerSize + dataSize);  // file size
    put32(bytes, 0);                      // reserved
    put32(bytes, headerSize);             // where the pixels start

    // Image header (40 bytes)
    put32(bytes, 40);        // size of this header
    put32(bytes, grid.N);    // width
    put32(bytes, grid.N);    // height
    put16(bytes, 1);         // color planes
    put16(bytes, 24);        // bits per pixel
    put32(bytes, 0);         // no compression
    put32(bytes, dataSize);  // pixel data size
    put32(bytes, 2835);      // horizontal resolution (72 DPI)
    put32(bytes, 2835);      // vertical resolution
    put32(bytes, 0);         // palette colors (unused)
    put32(bytes, 0);         // important colors (unused)

    // BMP rows go from bottom to top, which matches our j axis (up).
    for (int j = 0; j < grid.N; ++j)
    {
        for (int i = 0; i < grid.N; ++i)
        {
            const int c = grid.idx(i, j);
            unsigned char red, green, blue;
            if (grid.solid[c])
            {
                red = 60;
                green = 90;
                blue = 160;
            }
            else
            {
                const float s = std::clamp(grid.smoke[c], 0.0f, 1.0f);
                red = green = blue = static_cast<unsigned char>(s * 255.0f + 0.5f);
            }
            bytes.push_back(blue);  // BMP stores colors as blue, green, red
            bytes.push_back(green);
            bytes.push_back(red);
        }
        bytes.resize(headerSize + std::size_t(rowSize) * (j + 1), 0);  // row padding
    }

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    file.close();
    return !file.fail();
}
