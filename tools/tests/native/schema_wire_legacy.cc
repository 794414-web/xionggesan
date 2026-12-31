#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <iostream>

#include <capnp/schema.h>
#include <capnp/serialize.h>
#include <kj/io.h>

#include "cereal/gen/cpp/log.capnp.h"

namespace {
constexpr uint64_t mono_time = 0xfedcba9876543210ULL;

bool check_schema() {
  const char *names[] = {
    "slot26", "slot27", "slot28", "slot29", "slot30", "slot31",
    "slot32", "slot33", "slot34", "slot35", "slot36", "slot37",
    "slot38", "slot39", "slot40", "slot41",
    "slot42", "slot43", "slot44", "slot45",
    "slot46", "slot47", "slot48"
  };
  auto hud = capnp::Schema::from<cereal::CarControl::HUDControl>();
  for (unsigned i = 0; i < 23; ++i) {
    auto field = hud.getFieldByName(names[i]).getProto();
    auto expected = i < 14 ? capnp::schema::Type::INT8 : i < 16 ? capnp::schema::Type::FLOAT32 :
                    i < 20 ? capnp::schema::Type::UINT16 : i == 20 ? capnp::schema::Type::UINT8 :
                    i == 21 ? capnp::schema::Type::BOOL : capnp::schema::Type::UINT64;
    if (!field.getOrdinal().isExplicit() || field.getOrdinal().getExplicit() != i + 26 ||
        field.getSlot().getType().which() != expected) return false;
  }
  auto event = capnp::Schema::from<cereal::Event>().getFieldByName("customReserved1").getProto();
  if (!event.getOrdinal().isExplicit() || event.getOrdinal().getExplicit() != 108 ||
      event.getSlot().getType().which() != capnp::schema::Type::STRUCT) return false;
  std::cout << "{\"role\":\"legacy\",\"checked_hud_ordinal_types\":23,\"event_ordinal\":108}" << std::endl;
  return true;
}

bool write_legacy(const char *path) {
  capnp::MallocMessageBuilder message;
  auto event = message.initRoot<cereal::Event>();
  event.setLogMonoTime(mono_time);
  event.initCustomReserved1();
  int fd = open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  try {
    capnp::writeMessageToFd(fd, message);
  } catch (...) {
    close(fd);
    throw;
  }
  return close(fd) == 0;
}

bool read_legacy(const char *path, const char *relay_path = nullptr) {
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  kj::AutoCloseFd owned(fd);
  capnp::StreamFdMessageReader message(fd);
  auto event = message.getRoot<cereal::Event>();
  if (event.getLogMonoTime() != mono_time || !event.isCustomReserved1()) return false;
  if (relay_path != nullptr) {
    // A genuine old reader copies its message without interpreting the new
    // struct's fields. The new reader must recover those unknown bytes intact.
    capnp::MallocMessageBuilder relay;
    relay.setRoot(event);
    int out = open(relay_path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (out < 0) return false;
    try {
      capnp::writeMessageToFd(out, relay);
    } catch (...) {
      close(out);
      throw;
    }
    return close(out) == 0;
  }
  return true;
}

bool write_hud_legacy(const char *path) {
  capnp::MallocMessageBuilder message;
  auto event = message.initRoot<cereal::Event>();
  event.setLogMonoTime(mono_time);
  auto control = event.initCarControl();
  auto hud = control.initHudControl();
  hud.setSlot26(-128);
  hud.setSlot27(0);
  hud.setSlot28(127);
  hud.setSlot29(-1);
  hud.setSlot30(-128);
  hud.setSlot31(-2);
  hud.setSlot32(0);
  hud.setSlot33(1);
  hud.setSlot34(127);
  hud.setSlot35(-127);
  hud.setSlot36(64);
  hud.setSlot37(-16);
  hud.setSlot38(-99);
  hud.setSlot39(0);
  hud.setSlot40(-12.5F);
  hud.setSlot41(0.625F);
  hud.setSlot42(0);
  hud.setSlot43(65535);
  hud.setSlot44(32768);
  hud.setSlot45(1);
  hud.setSlot46(255);
  hud.setSlot47(true);
  hud.setSlot48(0xfedcba9876543210ULL);
  int fd = open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  try {
    capnp::writeMessageToFd(fd, message);
  } catch (...) {
    close(fd);
    throw;
  }
  return close(fd) == 0;
}

bool read_hud_legacy(const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  kj::AutoCloseFd owned(fd);
  capnp::StreamFdMessageReader message(fd);
  auto event = message.getRoot<cereal::Event>();
  if (event.getLogMonoTime() != mono_time || !event.isCarControl()) return false;
  auto hud = event.getCarControl().getHudControl();
  return hud.getSlot26() == -128 && hud.getSlot27() == 0 && hud.getSlot28() == 127 &&
         hud.getSlot29() == -1 && hud.getSlot30() == -128 && hud.getSlot31() == -2 &&
         hud.getSlot32() == 0 && hud.getSlot33() == 1 && hud.getSlot34() == 127 &&
         hud.getSlot35() == -127 && hud.getSlot36() == 64 && hud.getSlot37() == -16 &&
         hud.getSlot38() == -99 && hud.getSlot39() == 0 && hud.getSlot40() == -12.5F &&
         hud.getSlot41() == 0.625F && hud.getSlot42() == 0 && hud.getSlot43() == 65535 &&
         hud.getSlot44() == 32768 && hud.getSlot45() == 1 && hud.getSlot46() == 255 &&
         hud.getSlot47() && hud.getSlot48() == 0xfedcba9876543210ULL;
}
}  // namespace

int main(int argc, char **argv) {
  if (!check_schema()) return 65;
  if (argc == 4 && std::strcmp(argv[1], "relay-nav") == 0) return read_legacy(argv[2], argv[3]) ? 0 : 6;
  if (argc != 3) return 64;
  if (std::strcmp(argv[1], "write-nav") == 0) return write_legacy(argv[2]) ? 0 : 2;
  if (std::strcmp(argv[1], "read-nav") == 0) return read_legacy(argv[2]) ? 0 : 3;
  if (std::strcmp(argv[1], "write-hud") == 0) return write_hud_legacy(argv[2]) ? 0 : 4;
  if (std::strcmp(argv[1], "read-hud") == 0) return read_hud_legacy(argv[2]) ? 0 : 5;
  return 64;
}
