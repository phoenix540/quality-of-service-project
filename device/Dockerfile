FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    snmpd snmp procps net-tools iproute2 iputils-ping \
    && rm -rf /var/lib/apt/lists/*

COPY snmpd.conf /etc/snmp/snmpd.conf

EXPOSE 161/udp

CMD ["snmpd", "-f", "-Lo"]