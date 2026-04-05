import paho.mqtt.client as mqtt
import time
import os
from dotenv import load_dotenv
load_dotenv()
user = os.environ["MQTT_USERNAME"]
password = os.environ["MQTT_PASSWORD"]
def notifyViaHA():
    client = mqtt.Client()
    client.username_pw_set(user, password)
    client.connect("192.168.0.240", 1883)
    client.loop_start()
    client.publish("homeassistant/lol_auto_accept/state", "activate")
    time.sleep(0.2)  # let the publish leave the client
    client.loop_stop()
    client.disconnect()

notifyViaHA()