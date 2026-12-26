#pragma once

#include <string>

#include "Grid.h"

// Saves the smoke field as a grayscale image (24-bit BMP, one pixel per cell).
// Smoke 0 is black, 1 is white; values outside [0, 1] are clamped.
// Solid cells are drawn in blue. Returns false if the file could not be written.
bool saveSmokeImage(const Grid& grid, const std::string& path);
