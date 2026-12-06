FROM python:3.12-slim

ARG LDAP_USERNAME
ARG LDAP_UID
ARG LDAP_GROUPNAME
ARG LDAP_GID
ARG TEAM_GROUPNAME
ARG TEAM_GID
RUN groupadd ${LDAP_GROUPNAME} --gid ${LDAP_GID} \
 && groupadd ${TEAM_GROUPNAME} --gid ${TEAM_GID} \
 && useradd -m -s /bin/bash -g ${LDAP_GROUPNAME} -G ${TEAM_GROUPNAME} -u ${LDAP_UID} ${LDAP_USERNAME}

RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
    numpy==2.4.6 scipy==1.18.0 pandas==3.0.3 mne==1.13.2 scikit-learn==1.9.0 matplotlib \
    szcore-evaluation==0.0.7 pyedflib==0.1.42

WORKDIR /home/${LDAP_USERNAME}/DBConformer
COPY --chown=${LDAP_UID}:${LDAP_GID} src/ src/
COPY --chown=${LDAP_UID}:${LDAP_GID} models/dbconformer_nicu_final.pt models/

USER ${LDAP_USERNAME}
ENV PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
