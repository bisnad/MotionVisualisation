from DMXEnttecPro import Controller
import json

config = { "port": "COM10",
          "light_properties_file": "configs/light_properties_beamZ_Panther15.json" }

class DMXController:
    def __init__(self, config):
        
        port = config["port"]
        light_properties_file = config["light_properties_file"]
        
        self.dmx_controller = Controller(port, auto_submit=False)
        self.loadLightProperties(light_properties_file)
        
    def close(self):
        
        self.dmx_controller.close()

    def loadLightProperties(self, file_path):
        
        with open(file_path) as json_data:
            self.light_properties = json.load(json_data)
            
        self.pan_range = self.light_properties["pan_angle_range"]
        self.tilt_range = self.light_properties["tilt_angle_range"]
        self.channel_count = self.light_properties["dmx_channel_count"]
        self.pan_channel = self.light_properties["dmx_pan_channel"]
        self.tilt_channel = self.light_properties["dmx_tilt_channel"]
        self.intensity_channel = self.light_properties["dmx_intensity_channel"]
        self.shutter_channel = self.light_properties["dmx_shutter_channel"]
        self.color_white_channel = self.light_properties["dmx_color_white_channel"]
        self.color_red_channel = self.light_properties["dmx_color_red_channel"]
        self.color_green_channel = self.light_properties["dmx_color_green_channel"]
        self.color_blue_channel = self.light_properties["dmx_color_blue_channel"]
            
    def _set(self, light_nr, channel, value):
        if channel == -1:
            return
        v = int(round(max(0.0, min(1.0, float(value))) * 255))
        self.dmx_controller.set_channel(light_nr * self.channel_count + channel, v)

    def _set_angle(self, light_nr, channel, angle, rng):
        if channel == -1:
            return
        v = int(round((float(angle) + rng / 2.0) / rng * 255))
        v = max(0, min(255, v))
        self.dmx_controller.set_channel(light_nr * self.channel_count + channel, v)

    def set_shutter(self, n, v):     
        self._set(n, self.shutter_channel, v)

    def set_white(self, n, v):       
        self._set(n, self.color_white_channel, v)

    def set_intensity(self, n, v):   
        self._set(n, self.intensity_channel, v)

    def set_color_red(self, n, v):   
        self._set(n, self.color_red_channel, v)

    def set_color_green(self, n, v): 
        self._set(n, self.color_green_channel, v)

    def set_color_blue(self, n, v):  
        self._set(n, self.color_blue_channel, v)

    def set_pan_angle(self, n, a):   
        self._set_angle(n, self.pan_channel, a, self.pan_range)

    def set_tilt_angle(self, n, a):  
        self._set_angle(n, self.tilt_channel, a, self.tilt_range)

    def set_shutters(self, vals):    
        [self.set_shutter(i, v) for i, v in enumerate(vals)]

    def set_whites(self, vals):      
        [self.set_white(i, v) for i, v in enumerate(vals)]

    def set_intensities(self, vals): 
        [self.set_intensity(i, v) for i, v in enumerate(vals)]

    def set_pan_angles(self, vals):  
        [self.set_pan_angle(i, v) for i, v in enumerate(vals)]

    def set_tilt_angles(self, vals): 
        [self.set_tilt_angle(i, v) for i, v in enumerate(vals)]

    def send(self):
        self.dmx_controller.submit()
            