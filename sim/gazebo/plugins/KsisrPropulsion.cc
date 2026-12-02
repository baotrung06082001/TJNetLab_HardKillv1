#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <gz/plugin/Register.hh>
#include <gz/sim/Joint.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/common/Console.hh>
#include <sdf/Element.hh>

namespace drone_chase
{
class KsisrPropulsion : public gz::sim::System,
                        public gz::sim::ISystemConfigure,
                        public gz::sim::ISystemPreUpdate
{
  struct Rotor
  {
    std::string linkName, jointName;
    gz::sim::Link link;
    gz::sim::Joint joint;
  };

  public: void Configure(const gz::sim::Entity &_entity, const std::shared_ptr<const sdf::Element> &_sdf,
                         gz::sim::EntityComponentManager &_ecm, gz::sim::EventManager &) override
  {
    this->model = gz::sim::Model(_entity);
    auto get = [&](const char *k, double d) { return _sdf->HasElement(k) ? _sdf->Get<double>(k) : d; };
    this->rho = get("air_density", 1.2041);
    this->cda = get("body_drag_area", 0.0);
    this->kT = get("thrust_coef", 0.0);
    this->kQ = get("torque_coef", 0.0);
    this->cRd = get("rotor_drag_coef", 0.0);
    this->pitchSpeed = get("pitch_speed", 0.0);
    const std::string body = _sdf->HasElement("body_link") ? _sdf->Get<std::string>("body_link") : "base_link";
    this->bodyLink = gz::sim::Link(this->model.LinkByName(_ecm, body));
    if (!this->bodyLink.Valid(_ecm))
      gzerr << "[KsisrPropulsion] không thấy link thân " << body << "\n";
    else
      this->bodyLink.EnableVelocityChecks(_ecm, true);
    auto sdfc = std::const_pointer_cast<sdf::Element>(_sdf);
    for (auto r = sdfc->FindElement("rotor"); r; r = r->GetNextElement("rotor"))
    {
      Rotor ro;
      ro.linkName = r->Get<std::string>("link");
      ro.jointName = r->Get<std::string>("joint");
      ro.link = gz::sim::Link(this->model.LinkByName(_ecm, ro.linkName));
      ro.joint = gz::sim::Joint(this->model.JointByName(_ecm, ro.jointName));
      if (!ro.link.Valid(_ecm) || !ro.joint.Valid(_ecm))
      {
        gzerr << "[KsisrPropulsion] rotor " << ro.linkName << "/" << ro.jointName << " không hợp lệ\n";
        continue;
      }
      ro.link.EnableVelocityChecks(_ecm, true);
      ro.joint.EnableVelocityCheck(_ecm, true);
      this->rotors.push_back(ro);
    }
    gzmsg << "[KsisrPropulsion] " << this->rotors.size() << " rotor, k_T=" << this->kT << " k_Q=" << this->kQ
          << " CdA=" << this->cda << " pitch_speed=" << this->pitchSpeed << "\n";
  }

  public: void PreUpdate(const gz::sim::UpdateInfo &_info, gz::sim::EntityComponentManager &_ecm) override
  {
    if (_info.paused)
      return;
    for (auto &r : this->rotors)
    {
      const auto w = r.joint.Velocity(_ecm);
      const auto pose = r.link.WorldPose(_ecm);
      const auto vel = r.link.WorldLinearVelocity(_ecm);
      if (!w || w->empty() || !pose || !vel)
        continue;
      const double omega = (*w)[0];
      const gz::math::Vector3d axis = pose->Rot().RotateVector(gz::math::Vector3d::UnitZ);
      double f = 1.0;
      if (this->pitchSpeed > 0.0)
        f = std::max(0.0, 1.0 - vel->Dot(axis) / this->pitchSpeed);
      const gz::math::Vector3d thrust = axis * (this->kT * omega * omega * f);
      const gz::math::Vector3d vPerp = *vel - axis * vel->Dot(axis);
      const gz::math::Vector3d hForce = vPerp * (-this->cRd * std::abs(omega));
      const gz::math::Vector3d torque = axis * (-std::copysign(this->kQ * omega * omega, omega));
      r.link.AddWorldWrench(_ecm, thrust + hForce, torque);
    }
    if (this->cda > 0.0 && this->bodyLink.Valid(_ecm))
    {
      const auto v = this->bodyLink.WorldLinearVelocity(_ecm);
      const auto ang = this->bodyLink.WorldAngularVelocity(_ecm);
      gz::math::Vector3d force = gz::math::Vector3d::Zero;
      gz::math::Vector3d torque = gz::math::Vector3d::Zero;
      if (v && v->IsFinite())
      {
        const double vMag = std::min(v->Length(), 200.0);
        force = *v * (-0.5 * this->rho * this->cda * vMag);
      }
      if (ang && ang->IsFinite())
      {
        // Aerodynamic rotational damping (wings + tail fins) prevents explicit-Euler gyroscopic blowup during fast tumble.
        const double wMag = std::min(ang->Length(), 100.0);
        torque = *ang * (-(0.008 + 0.002 * wMag));
      }
      if (force.IsFinite() && torque.IsFinite())
        this->bodyLink.AddWorldWrench(_ecm, force, torque);
    }
  }

  private: gz::sim::Model model{gz::sim::kNullEntity};
  private: gz::sim::Link bodyLink{gz::sim::kNullEntity};
  private: std::vector<Rotor> rotors;
  private: double rho{1.2041}, cda{0}, kT{0}, kQ{0}, cRd{0}, pitchSpeed{0};
};
}  // namespace drone_chase

GZ_ADD_PLUGIN(drone_chase::KsisrPropulsion, gz::sim::System, drone_chase::KsisrPropulsion::ISystemConfigure,
              drone_chase::KsisrPropulsion::ISystemPreUpdate)
GZ_ADD_PLUGIN_ALIAS(drone_chase::KsisrPropulsion, "drone_chase::KsisrPropulsion")
