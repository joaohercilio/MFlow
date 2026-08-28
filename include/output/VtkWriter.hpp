#ifndef MFLOW_VTKWRITER_HPP
#define MFLOW_VTKWRITER_HPP

#include "core/Index.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

class VtkWriter
{
public:

    explicit VtkWriter(std::filesystem::path directory) : directory_(std::move(directory))
    {
        std::filesystem::create_directories(directory_);
    }

    void write(int step, const std::vector<dfloat> &mom, const std::vector<uint8_t> &regionId,
               const std::vector<uint8_t> &nodeKind) const
    {
        char name[64];
        std::snprintf(name, sizeof(name), "step_%06d.vti", step);
        const auto path = directory_ / name;

        std::ofstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("VtkWriter: cannot open '" + path.string() + "'");

        const size_t nodes = NODE_COUNT;
        const uint64_t scalarBytes = nodes * sizeof(float);
        const uint64_t vectorBytes = 3 * nodes * sizeof(float);

        uint64_t offset = 0;
        const auto array = [&](const char *type, const char *arrayName, int components,
                               uint64_t bytes) {
            file << "        <DataArray type=\"" << type << "\" Name=\"" << arrayName
                 << "\" NumberOfComponents=\"" << components
                 << "\" format=\"appended\" offset=\"" << offset << "\"/>\n";
            offset += sizeof(uint64_t) + bytes;
        };

        file << "<?xml version=\"1.0\"?>\n"
             << "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" "
             << "header_type=\"UInt64\">\n"
             << "  <ImageData WholeExtent=\"0 " << NX - 1 << " 0 " << NY - 1 << " 0 " << NZ - 1
             << "\" Origin=\"0 0 0\" Spacing=\"1 1 1\">\n"
             << "    <Piece Extent=\"0 " << NX - 1 << " 0 " << NY - 1 << " 0 " << NZ - 1 << "\">\n"
             << "      <PointData Scalars=\"rho\" Vectors=\"u\">\n";

        array("Float32", "rho", 1, scalarBytes);
        array("Float32", "u", 3, vectorBytes);
        array("UInt8", "nodeKind", 1, nodes);

        file << "      </PointData>\n    </Piece>\n  </ImageData>\n"
             << "  <AppendedData encoding=\"raw\">\n   _";

        std::vector<float> buffer(3 * nodes);

        const auto emit = [&](uint64_t bytes) {
            file.write(reinterpret_cast<const char *>(&bytes), sizeof(bytes));
            file.write(reinterpret_cast<const char *>(buffer.data()),
                       static_cast<std::streamsize>(bytes));
        };

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x)
                    buffer[(static_cast<size_t>(z) * NY + y) * NX + x] =
                        static_cast<float>(RHO_0 + mom[idxMomGlobal(x, y, z, M_RHO_INDEX)]);
        emit(scalarBytes);

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const size_t node = (static_cast<size_t>(z) * NY + y) * NX + x;
                    for (int d = 0; d < 3; ++d)
                        buffer[3 * node + d] =
                            static_cast<float>(mom[idxMomGlobal(x, y, z, M_UX_INDEX + d)] / SCALE_U);
                }
        emit(vectorBytes);

        std::vector<uint8_t> tag(nodes);
        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x)
                    tag[(static_cast<size_t>(z) * NY + y) * NX + x] =
                        nodeKind[regionId[idxScalarGlobal(x, y, z)]];

        file.write(reinterpret_cast<const char *>(&nodes), sizeof(uint64_t));
        file.write(reinterpret_cast<const char *>(tag.data()),
                   static_cast<std::streamsize>(nodes));

        file << "\n  </AppendedData>\n</VTKFile>\n";
    }

private:
    std::filesystem::path directory_;
};

#endif
