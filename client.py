import socket

host = "127.0.0.1"
port = 12345

client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((host, port))

while True:
    message = input("Client: ")
    client.send(message.encode())

    data = client.recv(1024)
    print("Server:", data.decode())