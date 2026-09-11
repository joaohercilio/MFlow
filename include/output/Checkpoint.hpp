#ifndef MFLOW_CHECKPOINT_HPP
#define MFLOW_CHECKPOINT_HPP

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/Index.hpp"

/**
 * @brief The moments of every node at one step, to resume a run from
 */
class Checkpoint
{
public:
    explicit Checkpoint(std::filesystem::path path) : path_(std::move(path)) {}

    [[nodiscard]] bool exists() const { return std::filesystem::exists(path_); }

    [[nodiscard]] const std::filesystem::path &path() const { return path_; }


    void save(int step, const std::vector<dfloat> &mom) const
    {
        std::filesystem::create_directories(path_.parent_path());

        auto temporary = path_;
        temporary += ".partial";

        {
            std::ofstream file(temporary, std::ios::binary);
            if (!file)
                throw std::runtime_error("Checkpoint: cannot open '" + temporary.string() + "'");

            const Header header = {{'M', 'R', 'L', 'B', 'M', 'C', 'K', '1'},
                                   NX, NY, NZ, static_cast<int32_t>(sizeof(dfloat)), step};

            file.write(reinterpret_cast<const char *>(&header), sizeof(header));
            file.write(reinterpret_cast<const char *>(mom.data()),
                       static_cast<std::streamsize>(mom.size() * sizeof(dfloat)));

            if (!file)
                throw std::runtime_error("Checkpoint: cannot write '" + temporary.string() + "'");
        }

        std::filesystem::rename(temporary, path_);
    }


    /** @returns The step the checkpoint was taken at */
    int load(std::vector<dfloat> &mom) const
    {
        std::ifstream file(path_, std::ios::binary);
        if (!file) throw std::runtime_error("Checkpoint: cannot open '" + path_.string() + "'");

        Header header{};
        file.read(reinterpret_cast<char *>(&header), sizeof(header));

        if (!file || std::memcmp(header.magic, "MRLBMCK1", sizeof(header.magic)) != 0)
            throw std::runtime_error("Checkpoint: '" + path_.string() + "' is not a checkpoint");

        if (header.nx != NX || header.ny != NY || header.nz != NZ)
            throw std::runtime_error(
                "Checkpoint: '" + path_.string() + "' holds " + std::to_string(header.nx) + "x" +
                std::to_string(header.ny) + "x" + std::to_string(header.nz) + ", the case is " +
                std::to_string(NX) + "x" + std::to_string(NY) + "x" + std::to_string(NZ));

        if (header.precision != static_cast<int32_t>(sizeof(dfloat)))
            throw std::runtime_error("Checkpoint: '" + path_.string() + "' holds " +
                                     std::to_string(8 * header.precision) +
                                     "-bit floats, this build uses " +
                                     std::to_string(8 * sizeof(dfloat)));

        mom.resize(MOM_COUNT);
        file.read(reinterpret_cast<char *>(mom.data()),
                  static_cast<std::streamsize>(mom.size() * sizeof(dfloat)));

        if (!file) throw std::runtime_error("Checkpoint: '" + path_.string() + "' is truncated");

        return header.step;
    }

private:
    struct Header
    {
        char magic[8];
        int32_t nx, ny, nz;
        int32_t precision;
        int32_t step;
    };

    std::filesystem::path path_;
};

#endif //MFLOW_CHECKPOINT_HPP
