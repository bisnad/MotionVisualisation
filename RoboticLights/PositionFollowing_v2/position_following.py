"""
Robotic Lights point towards the position target points in space.
Light control Data is sent directly via DMX to the lights using the EnttecPro USB to DMX Interface and/or via OSC to another computer
"""

"""
Imports
"""

import json
import time
import dmx_controller as dmx
import osc_controller as osc
import light_setup as ls

"""
Setup DMX Controller
"""

dmx.config["port"] = "COM10"
dmx.config["light_properties_file"] = "configs/light_properties_beamZ_Panther15.json"

dmx_controller = dmx.DMXController(dmx.config)

"""
Setup Lights
"""

ls.config["dmx_controller"] = dmx_controller
ls.config["light_setup_file"] = "configs/light_setup_circle8.json" 


light_setup = ls.LightSetup(ls.config)

"""
Mocap Setup
"""

mocap_setup_file = "configs/mocap_setup.json"

with open(mocap_setup_file) as json_data:
    mocap_setup = json.load(json_data)

"""
Setup OSC Controller
"""

osc.config["dmx_controller"] = dmx_controller
osc.config["light_setup"] = light_setup
osc.config["mocap_setup"] = mocap_setup
osc.config["ip"] = "127.0.0.1"
osc.config["port"] = 9004

osc_controller = osc.OscController(osc.config)
                                   
osc_controller.start_osc_server()

try:
    while True:
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    osc_controller.stop_osc_server()
    dmx_controller.close()






"""
osc_controller.stop_osc_server()
dmx_controller.close()
"""

                                   



