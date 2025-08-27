import requests
import json

url = "http://localhost:8000/generate_radar"
headers = {"Content-Type": "application/json"}

# Example payload for outfielder comparison
payload = {
    "league": "Premier League",
    "season": "2023-2024",
    "player1": "Bruno Fernandes",
    "player2": "Kevin De Bruyne",
    "selected_params": ["Goals", "Assists", "xG"],
    "lower_is_better": ["Miscontrol"],
    "comparison_type": "outfielder"
}

response = requests.post(url, headers=headers, data=json.dumps(payload))

if response.status_code == 200:
    data = response.json()
    image_base64 = data["image"]
    # Decode and save the image
    import base64
    with open("radar_chart.png", "wb") as f:
        f.write(base64.b64decode(image_base64))
    print("Image saved as radar_chart.png")
else:
    print(f"Error: {response.status_code} - {response.text}")