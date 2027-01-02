# The regular fixture manages the lifetime of the runtime and MPI. Exercise application startup in a fresh process instead.
add_executable(runtime_startup runtime_startup.cc)
set_test_target_parameters(runtime_startup runtime_startup.cc)
add_test(NAME runtime_startup COMMAND runtime_startup retry)
add_test(NAME runtime_startup_exit COMMAND runtime_startup exit)
add_test(NAME runtime_startup_shutdown COMMAND runtime_startup shutdown)
set_tests_properties(runtime_startup runtime_startup_exit runtime_startup_shutdown PROPERTIES TIMEOUT 120)

if(NOT CELERITY_ENABLE_MPI)
  return()
endif()

if(MPIEXEC_EXECUTABLE)
  add_test(NAME runtime_startup_partial
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:runtime_startup> ${MPIEXEC_POSTFLAGS} partial)
  set_tests_properties(runtime_startup_partial PROPERTIES LABELS mpi PROCESSORS 2 TIMEOUT 120)
endif()

set(SYSTEM_TEST_TARGETS
  distr_tests
  mpi_tests
)

foreach(TEST_TARGET ${SYSTEM_TEST_TARGETS})
  set(TEST_SOURCE ${TEST_TARGET}.cc)

  add_executable(${TEST_TARGET} ${TEST_SOURCE})
  target_link_libraries(${TEST_TARGET} PRIVATE test_main)
  set_test_target_parameters(${TEST_TARGET} ${TEST_SOURCE})

  ParseAndAddCatchTests_ParseFile(${TEST_SOURCE} ${TEST_TARGET})
endforeach()
