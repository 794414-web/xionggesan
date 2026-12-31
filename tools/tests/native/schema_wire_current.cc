#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include <capnp/schema.h>
#include <capnp/serialize.h>
#include <kj/io.h>

#include "cereal/gen/cpp/log.capnp.h"

namespace {
constexpr int32_t left_blind = -103;
constexpr int32_t right_blind = 202;
constexpr int32_t left_line = -17;
constexpr int32_t right_line = 29;
constexpr int32_t left_device = 0x1234567;
constexpr int32_t right_device = -0x1234567;
constexpr int32_t lf_valid = 1;
constexpr int32_t lb_valid = -1;
constexpr int32_t rf_valid = 0;
constexpr int32_t rb_valid = 2;
constexpr int32_t lf = -1000001;
constexpr int32_t lb = 1000002;
constexpr int32_t rf = -1000003;
constexpr int32_t rb = 1000004;
constexpr uint64_t mono_time = 0xfedcba9876543210ULL;

bool check_schema() {
  const char *names[] = {
    "steerResponseMode", "highBeamControlMode", "laneCenteringIconMode",
    "stockLongitudinalMaxEgoSpeed", "stockLongitudinalMaxLeadDistance", "accResumeOnAccelerator",
    "laneChangeState", "laneChangeDirection", "highBeamPulseCount", "stockLongitudinalMaxLeadSpeed",
    "stockLongitudinalMaxSteeringAngle", "leadAcceleration", "accResumeOnClosingGap", "accResumeMinimumSpeed",
    "cruiseTargetSpeed", "driverSteeringWeight", "stockLongitudinalMaxEgoSpeedWide",
    "stockLongitudinalMaxLeadSpeedWide", "stockLongitudinalMaxSteeringAngleWide",
    "stockLongitudinalMaxLeadDistanceWide", "stockLongitudinalThresholdsVersion",
    "autoResumeInputValid", "autoResumeInputMonoTime"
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
  auto event = capnp::Schema::from<cereal::Event>().getFieldByName("amapNavi").getProto();
  if (!event.getOrdinal().isExplicit() || event.getOrdinal().getExplicit() != 108 ||
      event.getSlot().getType().which() != capnp::schema::Type::STRUCT) return false;
  std::cout << "{\"role\":\"current\",\"checked_hud_ordinal_types\":23,\"event_ordinal\":108}" << std::endl;
  return true;
}

bool write_current(const char *path) {
  capnp::MallocMessageBuilder message;
  auto event = message.initRoot<cereal::Event>();
  event.setLogMonoTime(mono_time);
  auto nav = event.initAmapNavi();
  nav.setLeftBlind(left_blind);
  nav.setRightBlind(right_blind);
  nav.setLineValid(true);
  nav.setLeftLine(left_line);
  nav.setRightLine(right_line);
  nav.setLeftDevice(left_device);
  nav.setRightDevice(right_device);
  nav.setLfDrelValid(lf_valid);
  nav.setLbDrelValid(lb_valid);
  nav.setRfDrelValid(rf_valid);
  nav.setRbDrelValid(rb_valid);
  nav.setLfDrel(lf);
  nav.setLbDrel(lb);
  nav.setRfDrel(rf);
  nav.setRbDrel(rb);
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

bool read_current(const char *path, bool empty = false) {
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  kj::AutoCloseFd owned(fd);
  capnp::StreamFdMessageReader message(fd);
  auto event = message.getRoot<cereal::Event>();
  if (event.getLogMonoTime() != mono_time || !event.isAmapNavi()) return false;
  auto nav = event.getAmapNavi();
  if (empty) {
    return nav.getLeftBlind() == 0 && nav.getRightBlind() == 0 && !nav.getLineValid() &&
           nav.getLeftLine() == 0 && nav.getRightLine() == 0 && nav.getLeftDevice() == 0 &&
           nav.getRightDevice() == 0 && nav.getLfDrelValid() == 0 && nav.getLbDrelValid() == 0 &&
           nav.getRfDrelValid() == 0 && nav.getRbDrelValid() == 0 && nav.getLfDrel() == 0 &&
           nav.getLbDrel() == 0 && nav.getRfDrel() == 0 && nav.getRbDrel() == 0;
  }
  return nav.getLeftBlind() == left_blind && nav.getRightBlind() == right_blind && nav.getLineValid() &&
         nav.getLeftLine() == left_line && nav.getRightLine() == right_line && nav.getLeftDevice() == left_device &&
         nav.getRightDevice() == right_device && nav.getLfDrelValid() == lf_valid && nav.getLbDrelValid() == lb_valid &&
         nav.getRfDrelValid() == rf_valid && nav.getRbDrelValid() == rb_valid && nav.getLfDrel() == lf &&
         nav.getLbDrel() == lb && nav.getRfDrel() == rf && nav.getRbDrel() == rb;
}

bool write_hud_current(const char *path) {
  capnp::MallocMessageBuilder message;
  auto event = message.initRoot<cereal::Event>();
  event.setLogMonoTime(mono_time);
  auto control = event.initCarControl();
  auto hud = control.initHudControl();
  hud.setSteerResponseMode(-128);
  hud.setHighBeamControlMode(0);
  hud.setLaneCenteringIconMode(127);
  hud.setStockLongitudinalMaxEgoSpeed(-1);
  hud.setStockLongitudinalMaxLeadDistance(-128);
  hud.setAccResumeOnAccelerator(-2);
  hud.setLaneChangeState(0);
  hud.setLaneChangeDirection(1);
  hud.setHighBeamPulseCount(127);
  hud.setStockLongitudinalMaxLeadSpeed(-127);
  hud.setStockLongitudinalMaxSteeringAngle(64);
  hud.setLeadAcceleration(-16);
  hud.setAccResumeOnClosingGap(-99);
  hud.setAccResumeMinimumSpeed(0);
  hud.setCruiseTargetSpeed(-12.5F);
  hud.setDriverSteeringWeight(0.625F);
  hud.setStockLongitudinalMaxEgoSpeedWide(0);
  hud.setStockLongitudinalMaxLeadSpeedWide(65535);
  hud.setStockLongitudinalMaxSteeringAngleWide(32768);
  hud.setStockLongitudinalMaxLeadDistanceWide(1);
  hud.setStockLongitudinalThresholdsVersion(255);
  hud.setAutoResumeInputValid(true);
  hud.setAutoResumeInputMonoTime(0xfedcba9876543210ULL);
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

bool read_hud_current(const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  kj::AutoCloseFd owned(fd);
  capnp::StreamFdMessageReader message(fd);
  auto event = message.getRoot<cereal::Event>();
  if (event.getLogMonoTime() != mono_time || !event.isCarControl()) return false;
  auto hud = event.getCarControl().getHudControl();
  return hud.getSteerResponseMode() == -128 && hud.getHighBeamControlMode() == 0 &&
         hud.getLaneCenteringIconMode() == 127 && hud.getStockLongitudinalMaxEgoSpeed() == -1 &&
         hud.getStockLongitudinalMaxLeadDistance() == -128 && hud.getAccResumeOnAccelerator() == -2 &&
         hud.getLaneChangeState() == 0 && hud.getLaneChangeDirection() == 1 && hud.getHighBeamPulseCount() == 127 &&
         hud.getStockLongitudinalMaxLeadSpeed() == -127 && hud.getStockLongitudinalMaxSteeringAngle() == 64 &&
         hud.getLeadAcceleration() == -16 && hud.getAccResumeOnClosingGap() == -99 && hud.getAccResumeMinimumSpeed() == 0 &&
         hud.getCruiseTargetSpeed() == -12.5F && hud.getDriverSteeringWeight() == 0.625F &&
         hud.getStockLongitudinalMaxEgoSpeedWide() == 0 && hud.getStockLongitudinalMaxLeadSpeedWide() == 65535 &&
         hud.getStockLongitudinalMaxSteeringAngleWide() == 32768 && hud.getStockLongitudinalMaxLeadDistanceWide() == 1 &&
         hud.getStockLongitudinalThresholdsVersion() == 255 && hud.getAutoResumeInputValid() &&
         hud.getAutoResumeInputMonoTime() == 0xfedcba9876543210ULL;
}
}  // namespace

int main(int argc, char **argv) {
  if (!check_schema()) return 65;
  if (argc != 3) return 64;
  if (std::strcmp(argv[1], "write-nav") == 0) return write_current(argv[2]) ? 0 : 2;
  if (std::strcmp(argv[1], "read-nav") == 0) return read_current(argv[2]) ? 0 : 3;
  if (std::strcmp(argv[1], "read-empty-nav") == 0) return read_current(argv[2], true) ? 0 : 6;
  if (std::strcmp(argv[1], "write-hud") == 0) return write_hud_current(argv[2]) ? 0 : 4;
  if (std::strcmp(argv[1], "read-hud") == 0) return read_hud_current(argv[2]) ? 0 : 5;
  return 64;
}
