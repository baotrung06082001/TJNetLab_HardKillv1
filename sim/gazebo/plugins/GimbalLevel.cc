#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

#include <gz/plugin/Register.hh>
#include <gz/math/Pose3.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/common/Console.hh>
#include <sdf/Element.hh>

namespace drone_chase
{
class GimbalLevel : public gz::sim::System,
                    public gz::sim::ISystemConfigure,
                    public gz::sim::ISystemPreUpdate
{
  public: void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                         gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
  {
    const double d2r = M_PI / 180.0;
    auto get = [&](const char *k, double d) { return _sdf->HasElement(k) ? _sdf->Get<double>(k) : d; };
    auto gets = [&](const char *k, const char *d) { return _sdf->HasElement(k) ? _sdf->Get<std::string>(k) : std::string(d); };
    this->model = gz::sim::Model(_entity);
    this->gamma = get("pitch_deg", 0.0) * d2r;
    this->lo = get("lower_deg", -90.0) * d2r;
    this->hi = get("upper_deg", 90.0) * d2r;
    this->gain = get("gain", 40.0);
    this->maxRate = get("max_rate_dps", 600.0) * d2r;
    this->logPeriod = get("log_period_s", 1.0);
    const std::string jn = gets("joint", "cam_joint"), ln = gets("link", "cam_link");
    this->joint = gz::sim::Joint(this->model.JointByName(_ecm, jn));
    this->link = gz::sim::Link(this->model.LinkByName(_ecm, ln));
    if (!this->joint.Valid(_ecm) || !this->link.Valid(_ecm))
    {
      gzerr << "[GimbalLevel] không thấy khớp " << jn << " hoặc link " << ln << "\n";
      return;
    }
    this->joint.EnablePositionCheck(_ecm, true);
    this->ok = true;
    std::cerr << "[GimbalLevel] " << jn << ": trục quang chúc " << this->gamma / d2r << "° so với mặt phẳng ngang, khớp ["
          << this->lo / d2r << ", " << this->hi / d2r << "]°, k=" << this->gain << " 1/s, ω_max=" << this->maxRate / d2r
          << "°/s\n";
  }

  public: void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
  {
    if (!this->ok || _info.paused)
      return;
    const auto pose = this->link.WorldPose(_ecm);
    const auto pos = this->joint.Position(_ecm);
    if (!pose || !pos || pos->empty())
      return;
    const double g = (*pos)[0];
    const auto &q = pose->Rot();
    const gz::math::Vector3d xc = q.RotateVector(gz::math::Vector3d::UnitX), zc = q.RotateVector(gz::math::Vector3d::UnitZ);
    // Camera is body rotated around y_b by angle g: x_c = cos(g)*x_b - sin(g)*z_b, z_c = sin(g)*x_b + cos(g)*z_b (inverted below)
    const double c = std::cos(g), s = std::sin(g);
    const double A = c * xc.Z() + s * zc.Z();            // x_b . Up
    const double B = -s * xc.Z() + c * zc.Z();           // z_b . Up
    const double R = std::hypot(A, B);
    double gs;
    if (R > 1e-9)
    {
      const double k = std::clamp(-std::sin(this->gamma) / R, -1.0, 1.0);
      gs = std::acos(k) - std::atan2(B, A);
      gs = std::remainder(gs, 2.0 * M_PI);
    }
    else
      gs = g;
    gs = std::clamp(gs, this->lo, this->hi);
    const double dt = std::chrono::duration<double>(_info.dt).count();
    double ff = 0.0;
    if (this->havePrev && dt > 0.0)
      ff = std::remainder(gs - this->prev, 2.0 * M_PI) / dt;
    this->prev = gs;
    this->havePrev = true;
    const double w = std::clamp(ff + this->gain * (gs - g), -this->maxRate, this->maxRate);
    this->joint.SetVelocity(_ecm, {w});
    const double t = std::chrono::duration<double>(_info.simTime).count();
    const double r2d = 180.0 / M_PI;
    const double pitchDown = -std::asin(std::clamp(A, -1.0, 1.0)) * r2d;
    const double elev = std::asin(std::clamp(xc.Z(), -1.0, 1.0)) * r2d;
    this->winErr = std::max(this->winErr, std::abs(elev + this->gamma * r2d));   // Peak error within log window (captures transients)
    this->winPitch = std::max(this->winPitch, std::abs(pitchDown));
    if (this->logPeriod > 0.0 && t >= this->tLog)
    {
      this->tLog = t + this->logPeriod;
      std::cerr << "[GimbalLevel] GIMBAL t=" << t << " body_pitch_down=" << pitchDown << " joint=" << g * r2d
                << " joint_cmd=" << gs * r2d << " axis_elev=" << elev << " target_elev=" << -this->gamma * r2d
                << " win_max_abs_pitch=" << this->winPitch << " win_max_axis_err=" << this->winErr << "\n";
      this->winErr = this->winPitch = 0.0;
    }
  }

  private: gz::sim::Model model{gz::sim::kNullEntity};
  private: gz::sim::Joint joint{gz::sim::kNullEntity};
  private: gz::sim::Link link{gz::sim::kNullEntity};
  private: double gamma{0.0}, lo{-M_PI / 2}, hi{M_PI / 2}, gain{40.0}, maxRate{10.0}, prev{0.0}, logPeriod{1.0}, tLog{0.0}, winErr{0.0}, winPitch{0.0};
  private: bool havePrev{false}, ok{false};
};
}  // namespace drone_chase

GZ_ADD_PLUGIN(drone_chase::GimbalLevel, gz::sim::System, drone_chase::GimbalLevel::ISystemConfigure,
              drone_chase::GimbalLevel::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(drone_chase::GimbalLevel, "drone_chase::GimbalLevel")
