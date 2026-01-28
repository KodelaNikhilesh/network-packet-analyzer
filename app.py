from flask import Flask, render_template, request, send_file
import pandas as pd
import os
import matplotlib.pyplot as plt
from fpdf import FPDF
from scapy.all import rdpcap, IP, TCP, UDP, ICMP
from sklearn.ensemble import IsolationForest
import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"
CHART_FOLDER = "static/charts"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)

# ---------------- PCAPNG PARSER ---------------- #
def parse_pcapng(filepath):
    packets = rdpcap(filepath)
    rows = []

    for pkt in packets:
        if IP in pkt:
            protocol = "OTHER"
            sport = dport = None

            if TCP in pkt:
                sport = pkt[TCP].sport
                dport = pkt[TCP].dport
                if sport == 80 or dport == 80:
                    protocol = "HTTP"
                elif sport == 443 or dport == 443:
                    protocol = "HTTPS"
                else:
                    protocol = "TCP"

            elif UDP in pkt:
                sport = pkt[UDP].sport
                dport = pkt[UDP].dport
                if sport == 53 or dport == 53:
                    protocol = "DNS"
                else:
                    protocol = "UDP"

            elif ICMP in pkt:
                protocol = "ICMP"

            rows.append({
                "Source": pkt[IP].src,
                "Destination": pkt[IP].dst,
                "Protocol": protocol,
                "Length": int(len(pkt)),
                "Time": datetime.datetime.fromtimestamp(float(pkt.time))  # ✅ FIX
            })

    df = pd.DataFrame(rows)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")  # extra safety
    return df

# ---------------- HOME ---------------- #
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")

        if not file or not (file.filename.endswith(".csv") or file.filename.endswith(".pcapng")):
            return "Upload a valid CSV or PCAPNG file"

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        if file.filename.endswith(".pcapng"):
            df = parse_pcapng(path)
        else:
            df = pd.read_csv(path)
            if "Time" not in df.columns:
                df["Time"] = pd.to_datetime(df.index, unit="s", errors="coerce")
            else:
                df["Time"] = pd.to_datetime(df["Time"], errors="coerce")

        return analyze(df)

    return render_template("index.html")

# ---------------- ANALYSIS ---------------- #
def analyze(df):
    total_packets = len(df)

    protocol_stats = df["Protocol"].value_counts()
    top_sources = df["Source"].value_counts().head(5)

    # -------- ML ANOMALY DETECTION -------- #
    model = IsolationForest(contamination=0.05, random_state=42)
    df["Anomaly"] = model.fit_predict(df[["Length"]])
    anomalies = df[df["Anomaly"] == -1]

    # -------- TIMELINE -------- #
    timeline = df.groupby(df["Time"].dt.floor("min")).size()

    # -------- CHARTS -------- #
    create_charts(protocol_stats, top_sources, timeline)

    # -------- PDF -------- #
    generate_colored_pdf(total_packets, protocol_stats, len(anomalies))

    return render_template(
        "result.html",
        total_packets=total_packets,
        anomaly_count=len(anomalies)
    )

# ---------------- CHARTS ---------------- #
def create_charts(protocols, sources, timeline):
    protocols.plot(kind="bar", color="#22c55e")
    plt.title("Protocol Distribution")
    plt.tight_layout()
    plt.savefig("static/charts/protocols.png")
    plt.clf()

    sources.plot(kind="bar", color="#60a5fa")
    plt.title("Top Source IPs")
    plt.tight_layout()
    plt.savefig("static/charts/sources.png")
    plt.clf()

    timeline.plot(color="#f87171")
    plt.title("Traffic Timeline (Packets per Minute)")
    plt.tight_layout()
    plt.savefig("static/charts/timeline.png")
    plt.clf()

# ---------------- STYLED PDF ---------------- #
def generate_colored_pdf(total, protocols, anomalies):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.set_text_color(34, 197, 94)
    pdf.cell(0, 10, "Network Packet Analysis Report", ln=True, align="C")

    pdf.ln(8)

    pdf.set_font("Arial", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 8, "Summary", ln=True)

    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, f"Total Packets Analyzed: {total}", ln=True)
    pdf.cell(0, 8, f"ML Detected Anomalies: {anomalies}", ln=True)

    pdf.ln(6)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Protocol Distribution", ln=True)

    pdf.set_font("Arial", size=11)
    for p, c in protocols.items():
        pdf.cell(0, 7, f"{p}: {c}", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Traffic Visualizations", ln=True)

    pdf.image("static/charts/protocols.png", w=170)
    pdf.ln(5)
    pdf.image("static/charts/sources.png", w=170)
    pdf.ln(5)
    pdf.image("static/charts/timeline.png", w=170)

    pdf.output("reports/analysis_report.pdf")

# ---------------- DOWNLOAD ---------------- #
@app.route("/download")
def download():
    return send_file("reports/analysis_report.pdf", as_attachment=True)

# ---------------- GUIDE ---------------- #
@app.route("/guide")
def guide():
    return render_template("guide.html")

if __name__ == "__main__":
    app.run()
