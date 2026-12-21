import threading
import numpy as np

from pythonosc import dispatcher
from pythonosc import osc_server

config = {"dmx_controller": None, "light_setup": None, "mocap_setup": None,
          "ip": "127.0.0.1", "port": 9004}

class OscController:

    def __init__(self, config):
        self.dmx_controller = config["dmx_controller"]
        self.light_setup = config["light_setup"]
        self.mocap_setup = config["mocap_setup"]

        self.mocap_pos_scale = np.array(self.mocap_setup["pos_scale"], dtype=np.float32)
        self.mocap_pos_flip = [int(i) for i in self.mocap_setup["pos_flip"]]

        self.mocap_joints_selected = [0]
        self.lights_selected = [0]
        self.lock = threading.Lock()
        self.server = None
        self.closed = False

        self._setup_osc_receive(config)

    def _setup_osc_receive(self, config):
        self.osc_receive_ip = config["ip"]
        self.osc_receive_port = config["port"]

        d = self.dispatcher = dispatcher.Dispatcher()
        d.map("/mocap/*/joint/pos_world", self.setMocapJointPositionsOsc)
        d.map("/mocap/joint/select", self.setMocapJointsSelectOsc)
        d.map("/light/select", self.setLightsSelectOsc)
        d.map("/light/shutter", lambda a, *args: self._set_light_param(self.dmx_controller.set_shutter, args))
        d.map("/light/white", lambda a, *args: self._set_light_param(self.dmx_controller.set_white, args))
        d.map("/light/intensity", lambda a, *args: self._set_light_param(self.dmx_controller.set_intensity, args))
        d.map("/light/red", lambda a, *args: self._set_light_param(self.dmx_controller.set_color_red, args))
        d.map("/light/green", lambda a, *args: self._set_light_param(self.dmx_controller.set_color_green, args))
        d.map("/light/blue", lambda a, *args: self._set_light_param(self.dmx_controller.set_color_blue, args))
        d.map("/dmx/close", self.setDmxCloseOsc)

    def _start_osc_server(self):
        # single-threaded: frames are handled in order, no thread per message
        self.server = osc_server.BlockingOSCUDPServer(
            (self.osc_receive_ip, self.osc_receive_port), self.dispatcher)
        self.server.serve_forever()

    def start_osc_server(self):
        self.th = threading.Thread(target=self._start_osc_server, daemon=True)
        self.th.start()

    def stop_osc_server(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def setMocapJointPositionsOsc(self, address, *args):
        if self.closed:
            return
        positions = np.array(args, dtype=np.float32).reshape(-1, 3)
        positions = (positions * self.mocap_pos_scale)[:, self.mocap_pos_flip]

        with self.lock:
            joints = self.mocap_joints_selected
            lights = self.lights_selected

            pairs = [(j, l) for j, l in zip(joints, lights)
                     if 0 <= j < positions.shape[0] and 0 <= l < self.light_setup.light_count]
            if not pairs:
                return
            joint_ids, light_ids = zip(*pairs)

            self.light_setup.update_pan_tilt(positions[list(joint_ids)], list(light_ids))

            for l in light_ids:
                self.dmx_controller.set_pan_angle(l, float(self.light_setup.light_pans[l]))
                self.dmx_controller.set_tilt_angle(l, float(self.light_setup.light_tilts[l]))
            self.dmx_controller.send()

    def setMocapJointsSelectOsc(self, address, *args):
        with self.lock:
            self.mocap_joints_selected = [int(a) for a in args]

    def setLightsSelectOsc(self, address, *args):
        with self.lock:
            self.lights_selected = [int(a) for a in args]

    def _set_light_param(self, setter, args):
        if self.closed:
            return
        with self.lock:
            if len(args) == 1:
                for l in self.lights_selected:
                    setter(l, args[0])
            elif len(args) == len(self.lights_selected):
                for l, v in zip(self.lights_selected, args):
                    setter(l, v)
            elif len(args) == 2:
                setter(int(args[0]), args[1])
            self.dmx_controller.send()

    def setDmxCloseOsc(self, address, *args):
        with self.lock:
            self.closed = True
            self.dmx_controller.close()