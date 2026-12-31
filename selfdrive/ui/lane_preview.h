#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

namespace lane_preview {
using Sides = std::array<uint8_t, 2>;
constexpr uint8_t SOLID = 1;
constexpr uint8_t DASHED = 2;

struct Packet {
  uint64_t sof, eof, finish;
  uint32_t frame;
  uint8_t version, left, right, reserved;
};
static_assert(sizeof(Packet) == 32);

inline Sides validate(const Packet &p, uint64_t now, uint32_t frame, uint64_t eof) {
  if (p.version != 1 || p.reserved || p.left > DASHED || p.right > DASHED ||
      !p.sof || p.sof > p.eof || p.eof > p.finish || p.finish > now ||
      p.finish - p.sof > 450000000 || now - p.sof > 750000000 ||
      p.eof > eof || eof > now || now - eof > 200000000 ||
      frame - p.frame > 15 || (frame == p.frame) != (eof == p.eof)) return {};
  return {p.left, p.right};
}

inline Sides read_latest(uint32_t frame, uint64_t eof) {
#ifdef __linux__
  static const std::string directory = []() -> std::string {
    const char *value = std::getenv("Q8B_LANE_PREVIEW_DIR");
    if (!value) return {};
    std::string path(value);
    if (path.rfind("/dev/shm/", 0) != 0 || path.find('/', 9) != std::string::npos) return {};
    return path;
  }();
  if (directory.empty()) return {};
  int dir = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dir < 0) return {};
  struct stat st{};
  int fd = -1;
  if (fstat(dir, &st) == 0 && st.st_uid == getuid() && !(st.st_mode & 0077)) {
    fd = openat(dir, "lane.v1", O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
  }
  close(dir);
  if (fd < 0) return {};
  Packet packet{};
  bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
            st.st_size == sizeof(packet) && read(fd, &packet, sizeof(packet)) == sizeof(packet);
  close(fd);
  timespec ts{};
  if (ok && clock_gettime(CLOCK_BOOTTIME, &ts) == 0) {
    return validate(packet, ts.tv_sec * 1000000000ULL + ts.tv_nsec, frame, eof);
  }
#endif
  return {};
}

// The CP ribbon stores the near-to-far edge followed by its reversed opposite.
template <typename Polygon, typename Draw>
void draw_dashes(const Polygon &ribbon, Draw draw) {
  const int count = ribbon.size() / 2;
  for (int i = 0; i + 1 < count; i += 2) {
    Polygon dash;
    dash.push_back(ribbon[i]);
    dash.push_back(ribbon[i + 1]);
    dash.push_back(ribbon[2 * count - 2 - i]);
    dash.push_back(ribbon[2 * count - 1 - i]);
    draw(dash);
  }
}
}  // namespace lane_preview
