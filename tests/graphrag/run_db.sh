#!/bin/bash

docker run \
    --restart always \
    --publish=7474:7474 --publish=7687:7687 \
    --env NEO4J_AUTH=neo4j/test_password \
    --volume=$(pwd)/data:/data \
    neo4j:2025.02.0-bullseye