from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
from nst_model import stylize_image

app = Flask(__name__)
CORS(app)

@app.route('/stylize', methods=['POST'])
def stylize():
    data = request.get_json()
    content_data = base64.b64decode(data['content'].split(',')[1])
    style_data = base64.b64decode(data['style'].split(',')[1])

    output = stylize_image(content_data, style_data)
    return jsonify({'output': output})

if __name__ == '__main__':
    app.run(debug=True)
