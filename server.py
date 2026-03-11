import socket

host = "127.0.0.1"
port = 12345

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((host, port))
server.listen()

print("Server đang chạy...")

conn, addr = server.accept()
print("Client kết nối:", addr)

while True:
    data = conn.recv(1024)
    
    if not data:
        break
        
    message = data.decode()
    print("Client:", message)

    reply = input("Server: ")
    conn.send(reply.encode())

conn.close()