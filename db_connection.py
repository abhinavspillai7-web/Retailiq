import psycopg2 as ps
conn= ps.connect(database="retailiq",user="postgres",password="root123",host="localhost")
cur = conn.cursor()
