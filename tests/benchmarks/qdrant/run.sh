#!/bin/bash

if test -e "$WORKSPACE_DIR/tests/benchmarks/qdrant/glove-25-angular.hdf5"; then
    wget http://ann-benchmarks.com/glove-25-angular.hdf5
fi
docker pull qdrant/qdrant
docker run -p 6333:6333 -p 6334:6334 \
    -v "$(pwd)/qdrant_storage:/qdrant/storage:z" \
    qdrant/qdrant